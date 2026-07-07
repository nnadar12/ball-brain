import torch
import time
import json

MODEL_PATH = "../../models/nba_transformer_cpu_pt.pt"
VOCAB_PATH = "../../models/vocab.json"
BLOCK_SIZE = 64  # Must match the context window size used in Colab training

def profile_model():
    print("📋 Initializing Python TorchScript Inference Profiler...")

    # 1. Check for CPU baseline target
    device = "cpu"
    print(f"Using device: {device.upper()}")

    # 2. Load the compiled TorchScript model
    try:
        model = torch.jit.load(MODEL_PATH, map_location=device)
        model.eval()
        print("✅ TorchScript model loaded successfully!")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    # 3. Load Vocab to get actual size bounds
    with open(VOCAB_PATH, 'r') as f:
        vocab = json.load(f)
    vocab_size = len(vocab)

    # 4. Generate dummy input context representing a real game sequence (Batch size = 1)
    # Shaped like (1, BLOCK_SIZE)
    dummy_context = torch.randint(0, vocab_size, (1, BLOCK_SIZE), dtype=torch.long).to(device)

    # 5. Profile a single forward pass latency (The C++ engine's primary atomic operation)
    print("\nWarm-up execution pass...")
    with torch.no_grad():
        _ = model(dummy_context)  # Warm up the cache

    print("Running 100 isolated forward passes to measure average latency...")
    start_time = time.perf_counter()

    with torch.no_grad():
        for _ in range(100):
            logits = model(dummy_context)

    end_time = time.perf_counter()

    total_time_ms = (end_time - start_time) * 1000
    avg_latency_ms = total_time_ms / 1000

    print("\n=== Python Inference Profile Results ===")
    print(f"Total time for 100 runs: {total_time_ms:.2f} ms")
    print(f"Average single token inference latency: {avg_latency_ms:.4f} ms")
    print(f"Throughput: {1000 / avg_latency_ms:.2f} tokens/second")
    print(f"Logits tensor output dimensions: {logits.shape}")

if __name__ == "__main__":
    profile_model()
