import os
import sqlite3
import pandas as pd
import json

DB_PATH = "/home/nick/nba-transformer/data/nba_games.db"
VOCAB_PATH = "vocab.json"

class NBATokenizer:
    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}
        self.vocab_size = 0

        # Reserved special tokens
        self.PAD_TOKEN = "[PAD]" # Used to pad short sequences
        self.UNK_TOKEN = "[UNK]" # Used for rare/unknown events

    def build_vocab(self, db_path):
        """Queries the database to find all unique event signatures and builds the vocabulary map."""
        print("Creating vocabulary from database...")
        conn = sqlite3.connect(db_path)

        # Pull a robust slice of plays to capture varied play sub-types
        df = pd.read_sql("SELECT actionType, subType, shotResult FROM play_by_play LIMIT 250000", conn)
        conn.close()

        # Clean up strings and replace NaNs with standardized 'none' strings
        df['actionType'] = df['actionType'].fillna('unknown').astype(str).str.strip()
        df['subType'] = df['subType'].fillna('none').astype(str).str.strip()
        df['shotResult'] = df['shotResult'].fillna('none').astype(str).str.strip()

        # Create a detailed composite signature string
        df['signature'] = df['actionType'] + "_" + df['subType'] + "_" + df['shotResult']
        unique_sigs = df['signature'].unique()

        # Initialize dictionary with special tokens
        self.token_to_id = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}

        current_id = 2
        for sig in sorted(unique_sigs):
            if sig.strip() and sig not in self.token_to_id:
                self.token_to_id[sig] = current_id
                current_id += 1

        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        self.vocab_size = len(self.token_to_id)
        print(f"✅ Vocabulary built! Unique detailed events found: {self.vocab_size}")

        with open(VOCAB_PATH, 'w') as f:
            json.dump(self.token_to_id, f, indent=4)

    def load_vocab(self):
        """Loads a previously saved vocabulary map."""
        if os.path.exists(VOCAB_PATH):
            with open(VOCAB_PATH, 'r') as f:
                self.token_to_id = json.load(f)
            self.id_to_token = {int(v): k for k, v in self.token_to_id.items()}
            self.vocab_size = len(self.token_to_id)
        else:
            raise FileNotFoundError("Vocabulary file not found. Run build_vocab() first.")

    def encode(self, action_type, sub_type, shot_result):
        """Converts a detailed real-world game play signature into its unique token ID integer."""
        act = str(action_type or 'unknown').strip()
        sub = str(sub_type or 'none').strip()
        res = str(shot_result or 'none').strip()

        sig = f"{act}_{sub}_{res}"
        return self.token_to_id.get(sig, self.token_to_id[self.UNK_TOKEN])

    def decode(self, token_id):
        """Converts an integer token ID back into its human-readable play signature."""
        return self.id_to_token.get(token_id, self.UNK_TOKEN)


if __name__ == "__main__":
    # Initialize tokenizer and build vocab
    tokenizer = NBATokenizer()
    tokenizer.build_vocab(DB_PATH)

    # Verify how the updated encoder processes specific events
    test_id = tokenizer.encode("Made Shot", "Step Back Jump Shot", "Made")
    print(f"\nSample Encoding Test:")
    print(f"  -> 'Made Shot_Step Back Jump Shot_Made' -> Token ID: {test_id}")
    print(f"  -> Token ID {test_id} -> decoded back to: '{tokenizer.decode(test_id)}'")

    # Test loading and tokenizing a real sequence from an individual game
    print("\nTesting sequential token generation on a random game...")
    conn = sqlite3.connect(DB_PATH)
    sample_game = pd.read_sql("SELECT gameId FROM play_by_play LIMIT 1", conn)['gameId'].values[0]
    game_df = pd.read_sql(f"SELECT actionType, subType, shotResult FROM play_by_play WHERE gameId='{sample_game}' ORDER BY actionNumber", conn)
    conn.close()

    # Map raw rows to tokens using the 3 parameters
    game_tokens = [
        tokenizer.encode(row['actionType'], row['subType'], row['shotResult'])
        for _, row in game_df.iterrows()
    ]

    print(f"✅ Successfully tokenized Game ID {sample_game} into a sequence of {len(game_tokens)} integers!")
    print(f"First 10 sequential play tokens: {game_tokens[:10]}")
