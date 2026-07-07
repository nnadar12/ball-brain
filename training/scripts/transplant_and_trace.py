import torch
from model import NBATransformer

# 1. Initialize a clean, local architecture on the CPU with your exact vocab size
print("🛠️ Creating fresh local CPU model wrapper...")
local_model = NBATransformer(
    vocab_size=177,  # <--- Changed to match your exact 10-epoch run
    block_size=64,
    n_embd=128,
    n_head=4,
    n_layer=4
).to("cpu")

# 2. Extract the weights out of your old downloaded file
print("💾 Extracting trained parameters from the old binary...")
trained_jit = torch.jit.load("nba_transformer_pt.pt", map_location="cpu")
jit_weights = trained_jit.state_dict()

# 3. Create a clean dictionary for our clean model to use
target_state_dict = local_model.state_dict()
new_state_dict = {}

print("🧬 Splicing trained neurons into clean layout...")
jit_keys = list(jit_weights.keys())
local_keys = list(target_state_dict.keys())

if len(jit_keys) == len(local_keys):
    for j_key, l_key in zip(jit_keys, local_keys):
        new_state_dict[l_key] = jit_weights[j_key]

    local_model.load_state_dict(new_state_dict)
    print("✅ Parameter map successfully transplanted!")

    # 4. Save a fresh, pristine CPU-only trace
    print("⚡ Compiling clean CPU-friendly TorchScript trace...")
    dummy_input = torch.randint(0, 177, (1, 64))

    with torch.no_grad():
        traced_model = torch.jit.trace(local_model, dummy_input, check_trace=False)
        traced_model.save("nba_games_smart.pt")
    print("🎉 Complete! You have saved a clean CPU model as 'nba_games_smart.pt'")
else:
    print(f"❌ Structural mismatch: JIT file has {len(jit_keys)} parameters, but local code has {len(local_keys)}.")
