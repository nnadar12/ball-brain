#ifndef VOCAB_MAPPER_HPP
#define VOCAB_MAPPER_HPP

#include <string>
#include <unordered_map>
#include <fstream>
#include <iostream>

class VocabMapper {
private:
    std::unordered_map<std::string, int64_t> token_to_id;
    std::unordered_map<int64_t, std::string> id_to_token;

public:
    bool load(const std::string& vocab_path) {
        std::ifstream file(vocab_path);
        if (!file.is_open()) {
            std::cerr << "❌ Failed to open vocab file: " << vocab_path << std::endl;
            return false;
        }

        // Simple manual/basic JSON parsing for string-to-int mapping
        std::string line;
        while (std::getline(file, line)) {
            size_t colon = line.find(':');
            if (colon != std::string::npos) {
                size_t q1 = line.find('"');
                size_t q2 = line.find('"', q1 + 1);
                if (q1 != std::string::npos && q2 != std::string::npos) {
                    std::string token = line.substr(q1 + 1, q2 - q1 - 1);
                    int64_t id = std::stoll(line.substr(colon + 1));
                    token_to_id[token] = id;
                    id_to_token[id] = token;
                }
            }
        }
        std::cout << "✅ Vocab loaded! Total tokens: " << token_to_id.size() << std::endl;
        return true;
    }

    int64_t get_id(const std::string& token) const {
        auto it = token_to_id.find(token);
        if (it != token_to_id.end()) return it->second;
        return 0; // Default to 0 ([UNK]) if not found
    }

    std::string get_token(int64_t id) const {
        auto it = id_to_token.find(id);
        if (it != id_to_token.end()) return it->second;
        return "[UNK]";
    }

    size_t size() const { return token_to_id.size(); }
};

#endif