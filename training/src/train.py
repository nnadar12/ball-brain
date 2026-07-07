import os
import torch
from torch.utils.data import DataLoader
from tokenizer import NBATokenizer
from dataset import NBAGameDataset
from model import NBATransformer

def run_local_smoke_test():
    # 1. Hyperparameters for local testing (Tiny network, small data)
    DB_PATH = "/home/nick/nba-transformer/data/nba_games.db"
    BATCH_SIZE = 4
    BLOCK_SIZE = 32
    LEARNING_RATE = 1e-3
    EPOCHS = 50

    print("Initializing components for local smoke test...")

    # 2. Load tokenizer and vocabulary
    tokenizer = NBATokenizer()
    tokenizer.load_vocab()

    # 3. Initialize dataset with a strict cap of 2 games to force rapid memorization
    dataset = NBAGameDataset(db_path=DB_PATH, tokenizer=tokenizer, block_size=BLOCK_SIZE, max_games=2)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 4. Instantiate a lightweight model profile to save laptop CPU cycles
    model = NBATransformer(
        vocab_size=tokenizer.vocab_size,
        block_size=BLOCK_SIZE,
        n_embd=48,
        n_head=3,
        n_layer=2
    )

    # Move model to CPU explicitly for the local test
    device = "cpu"
    model_to_device = model.to(device)

    # 5. Set up AdamW optimizer (Standard for Transformers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print(f"\n🚀 Starting local smoke test training loop ({EPOCHS} epochs)...")
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0
        batch_count = 0

        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            # Forward pass
            logits, loss = model(x_batch, y_batch)

            # Backward pass (Backpropagation)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batch_count += 1

        # Print progress every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == 0:
            avg_loss = total_loss / batch_count if batch_count > 0 else 0
            print(f"  Epoch {epoch+1:02d}/{EPOCHS} | Average Loss: {avg_loss:.4f}")

    print("\n✅ Local smoke test complete! If the loss decreased noticeably, your framework is solid.")

if __name__ == "__main__":
    run_local_smoke_test()
