import sqlite3
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizer import NBATokenizer

class NBAGameDataset(Dataset):
    def __init__(self, db_path, tokenizer, block_size=64, max_games=100):
        """
        Args:
            db_path (str): Path to the SQLite database.
            tokenizer (NBATokenizer): An initialized instance of your tokenizer.
            block_size (int): The context window length (T) for the Transformer.
            max_games (int): Caps the number of loaded games to keep things fast locally.
        """
        self.block_size = block_size
        self.tokenizer = tokenizer
        self.chunks = []

        # Connect to the database
        conn = sqlite3.connect(db_path)

        # Pull unique game IDs up to our local maximum limit
        games_df = pd.read_sql(f"SELECT DISTINCT gameId FROM play_by_play LIMIT {max_games}", conn)
        game_ids = games_df['gameId'].tolist()

        print(f"Processing and tokenizing {len(game_ids)} games from database...")

        for gid in game_ids:
            # Fetch all plays for the specific game, ordered strictly by execution sequence
            game_df = pd.read_sql(
                f"SELECT actionType, subType, shotResult FROM play_by_play WHERE gameId='{gid}' ORDER BY actionNumber",
                conn
            )

            # Map raw rows directly into integer token sequences
            tokens = [
                self.tokenizer.encode(row['actionType'], row['subType'], row['shotResult'])
                for _, row in game_df.iterrows()
            ]

            # We need at least block_size + 1 tokens to construct a valid X and Y pair
            if len(tokens) <= block_size:
                continue

            # Create overlapping sliding windows out of this single game
            for i in range(len(tokens) - block_size):
                window = tokens[i : i + block_size + 1]
                self.chunks.append(window)

        conn.close()
        print(f"✅ Dataset construction complete! Formed {len(self.chunks)} total training windows.")

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        window = self.chunks[idx]

        # X: Input context window (length = block_size)
        # Y: Target window, shifted right by 1 token (length = block_size)
        x = torch.tensor(window[:-1], dtype=torch.long)
        y = torch.tensor(window[1:], dtype=torch.long)

        return x, y
"""

if __name__ == "__main__":
    # Local Smoke Test Configuration
    DB_PATH = "/home/nick/nba-transformer/data/nba_games.db"

    # 1. Instantiate and reload your vocabulary setup from Checkpoint 1
    tokenizer = NBATokenizer()
    tokenizer.load_vocab()

    # 2. Build the dataset using a small 10-game window size to verify it safely runs on your laptop
    print("Initializing local test dataset...")
    dataset = NBAGameDataset(db_path=DB_PATH, tokenizer=tokenizer, block_size=16, max_games=10)

    # 3. Wrap dataset in a PyTorch DataLoader to handle automatic shuffling and batching
    # Batch Size (B) = 4, Time Steps (T) = 16
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    # 4. Pull exactly one batch out of the stream to inspect the mathematical dimensions
    x_batch, y_batch = next(iter(dataloader))

    print("\n=== DataLoader Tensor Shape Verification ===")
    print(f"Input tensor batch shape X (B, T):  {x_batch.shape}")
    print(f"Target tensor batch shape Y (B, T): {y_batch.shape}")

    print("\n=== Sample Slice Inspection ===")
    print("First sample sequence input (X):")
    print(x_batch[0].tolist())
    print("First sample sequence target (Y) [Should be identical but shifted 1 position to the left]:")
    print(y_batch[0].tolist())
"""
