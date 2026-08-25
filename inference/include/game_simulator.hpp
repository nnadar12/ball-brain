#ifndef GAME_SIMULATOR_HPP
#define GAME_SIMULATOR_HPP

#include <torch/torch.h>
#include <string>
#include <vector>
#include <iostream>
#include "vocab_mapper.hpp"

enum class GameState {
    NORMAL_PLAY,
    NEEDS_REBOUND,
    FREE_THROW
};

class GameSimulator {
private:
    GameState current_state = GameState::NORMAL_PLAY;
    const VocabMapper& vocab;

public:
    GameSimulator(const VocabMapper& v) : vocab(v) {}

    // Modifies logits to set illegal choices to -infinity probability
    torch::Tensor apply_rule_masks(torch::Tensor logits, const std::string& last_play) {
        // Clone the tensor so we don't accidentally corrupt original model memory
        torch::Tensor masked_logits = logits.clone();

        // Access the tensor memory in C++ using a 2D Accessor
        // Shape of logits is [1, vocab_size]
        auto accessor = masked_logits.accessor<float, 2>();

        // 1. Always mask out [UNK] and generic tokens so they can never be generated
        for (size_t id = 0; id < vocab.size(); ++id) {
            std::string token_str = vocab.get_token(id);
            if (token_str == "[UNK]" || token_str == "unknown" || token_str == "period_start") {
                accessor[0][id] = -std::numeric_limits<float>::infinity();
            }
        }

        // 2. Check if the last play was a missed shot
        if (last_play.find("Missed Shot") != std::string::npos) {
            std::cout << "  [Rule Engine]: Missed shot detected! Enforcing Rebound/Foul..." << std::endl;

            // Loop over all tokens in the vocabulary
            for (size_t id = 0; id < vocab.size(); ++id) {
                std::string token_str = vocab.get_token(id);

                // Check if this token is a legal play after a missed shot
                bool is_rebound = (token_str.find("Rebound") != std::string::npos);
                bool is_foul = (token_str.find("Foul") != std::string::npos);

                // If it's NOT a rebound and NOT a foul, mask it out!
                if (!is_rebound && !is_foul) {
                    accessor[0][id] = -std::numeric_limits<float>::infinity();
                }
            }
        }

        return masked_logits;
    }

    // Helper to sample the next token ID from the probability distribution
    int64_t sample_next_token(torch::Tensor masked_logits) {
        // Apply Softmax
        torch::Tensor probs = torch::softmax(masked_logits, /*dim=*/-1);
        
        // Multinomial sampling (1 sample)
        torch::Tensor sampled_id = torch::multinomial(probs, 1);
        return sampled_id.item<int64_t>();
    }
};

#endif