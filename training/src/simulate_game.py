import torch
import sqlite3
import json
import random

MODEL_PATH = "../../models/nba_games_smart.pt"
VOCAB_PATH = "../../models/vocab.json"
DB_PATH = "../../data/nba_games.db"  # Make sure this file is copied here
BLOCK_SIZE = 64

def load_resources():
    print("🧠 Loading model and mapping vocabulary...")
    # Load model
    model = torch.jit.load(MODEL_PATH, map_location="cpu")
    model.eval()

    # Load vocab maps
    with open(VOCAB_PATH, "r") as f:
        vocab = json.load(f)

    # Create reverse lookup map to translate integers back to basketball text
    inv_vocab = {v: k for k, v in vocab.items()}
    return model, vocab, inv_vocab

def get_real_game_start():
    print("📁 Fetching and formatting authentic play sequence...")
    conn = sqlite3.connect("../../data/nba_games.db")
    cursor = conn.cursor()

    # 1. Grab a valid gameId
    cursor.execute("SELECT gameId FROM play_by_play LIMIT 1 OFFSET ?", (random.randint(0, 100),))
    game_id = cursor.fetchone()[0]

    # 2. Fetch actionType, subType, and shotResult to reconstruct the training tokens
    cursor.execute("""
        SELECT actionType, subType, shotResult
        FROM play_by_play
        WHERE gameId = ?
        ORDER BY actionNumber ASC
    """, (game_id,))
    rows = cursor.fetchall()
    conn.close()

    # 3. Reconstruct the exact string format your training script used!
    # (Adjust this string interpolation if your training script formatted it slightly differently)
    formatted_plays = []
    for action, sub, result in rows:
        sub_str = sub if sub else ""
        res_str = result if result else ""

        # This mirrors standard play-by-play token flattening
        token_str = f"{action}_{sub_str}_{res_str}".strip("_")
        formatted_plays.append(token_str)

    return formatted_plays

def run_simulation():
    model, vocab, inv_vocab = load_resources()
    real_plays = get_real_game_start()

    if not real_plays:
        print("❌ Could not read any plays from nba_games.db")
        return

    # Let's prime the engine with the first 20 plays of the game
    prime_len = min(20, len(real_plays))
    seed_sequence = real_plays[:prime_len]

    print(f"\n🎬 Starting Seed History ({prime_len} actual opening plays):")
    for i, play in enumerate(seed_sequence):
        print(f"  {i+1}: {play}")

    # 💡 FIX: Safely fallback to '[UNK]' or 'unknown' if the DB's short string isn't an exact key
    encoded_context = []
    for play in seed_sequence:
        if play in vocab:
            encoded_context.append(vocab[play])
        elif "[UNK]" in vocab:
            encoded_context.append(vocab["[UNK]"])
        else:
            # Fallback to the first token if [UNK] string differs slightly in your json
            encoded_context.append(0)

    context_tensor = torch.tensor([encoded_context], dtype=torch.long) # Shape (1, T)

    print("\n🔮 Generative Model Simulation Starting...")
    print("-" * 50)

    # Generate 30 consecutive future plays
    for _ in range(30):
        input_tensor = context_tensor[:, -BLOCK_SIZE:]

        with torch.no_grad():
            logits = model(input_tensor)
            next_token_logits = logits[0, -1, :]

            # 💡 OPTIMIZATION: Zero out the probability of choosing an UNK token during generation
            # This forces the model to pick actual basketball plays
            for unk_key in ["[UNK]", "unknown", "unknown_none"]:
                if unk_key in vocab:
                    next_token_logits[vocab[unk_key]] = float('-inf')

            probs = torch.softmax(next_token_logits, dim=-1)
            next_token_id = torch.multinomial(probs, num_samples=1).item()

        # Append the predicted token ID directly (avoids text re-encoding issues)
        next_token_tensor = torch.tensor([[next_token_id]], dtype=torch.long)
        context_tensor = torch.cat((context_tensor, next_token_tensor), dim=1)

        # Translate token to human-readable text
        predicted_play_text = inv_vocab.get(next_token_id, f"Token_{next_token_id}")
        print(f"👉 PREDICTED PLAY: {predicted_play_text}")

if __name__ == "__main__":
    run_simulation()
