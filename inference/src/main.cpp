#include <torch/script.h> // Header for loading TorchScript models (.pt)
#include <iostream>
#include <vector>
#include <string>
#include "vocab_mapper.hpp"
#include "game_simulator.hpp"

int main() {
    std::cout << "🏀 Starting NBA C++ Game Simulation Engine..." << std::endl;

    // 1. Load Vocab Mapper
    VocabMapper vocab;
    if (!vocab.load("../../models/vocab.json")) {
        return -1;
    }

    // 2. Load TorchScript Model
    torch::jit::script::Module model;
    try {
        model = torch::jit::load("../../models/nba_games_smart.pt");
        model.eval(); // Put model in evaluation mode
        std::cout << "✅ TorchScript Model loaded successfully!" << std::endl;
    } catch (const c10::Error& e) {
        std::cerr << "❌ Error loading model: " << e.what() << std::endl;
        return -1;
    }

    // 3. Initialize Simulator State Machine
    GameSimulator simulator(vocab);

    // Initial starting sequence (last play was a missed shot)
    std::string current_play = "Missed Shot_Jump Shot_Missed";
    std::vector<int64_t> context_ids = { vocab.get_id(current_play) };

    std::cout << "\n🎬 Seed Play: " << current_play << std::endl;
    std::cout << "🔮 Generating 10 rules-enforced predictions:\n" << std::endl;

    for (int step = 0; step < 10; ++step) {
        // Prepare context input tensor for LibTorch: Shape (1, Sequence Length)
        torch::Tensor input_tensor = torch::tensor(context_ids, torch::kInt64).unsqueeze(0); // Add batch dimension

        // Run forward pass through the model
        std::vector<torch::IValue> inputs;
        inputs.push_back(input_tensor);
        
        // Get model output tensor
        torch::Tensor logits = model.forward(inputs).toTensor();

        // Grab logits for the VERY LAST predicted token position -> Shape [1, vocab_size]
        torch::Tensor last_token_logits = logits.select(/*dim=*/1, /*index=*/logits.size(1) - 1);

        // Apply our C++ Rule Masks!
        torch::Tensor masked_logits = simulator.apply_rule_masks(last_token_logits, current_play);

        // Sample next token ID
        int64_t next_id = simulator.sample_next_token(masked_logits);
        current_play = vocab.get_token(next_id);

        std::cout << "👉 Play " << step + 1 << ": " << current_play << std::endl;

        // Append predicted ID to context for autoregressive generation
        context_ids.push_back(next_id);
    }

    return 0;
}