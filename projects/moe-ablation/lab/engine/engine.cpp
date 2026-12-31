// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris

// Reads and steers a GGUF model with llama.cpp, one JSON command per line on the standard input and
// one JSON answer per line on the standard output:
//
//   {"do": "states", "prompts": [...], "output": "file"}
//       writes what each layer but the last one gives for the last token of each prompt, as
//       float32 [prompt][layer][hidden];
//   {"do": "steer", "vectors": "file"}
//       from now on, adds to what each layer gives a vector of the file, float32 [layer][hidden]
//       from the layer 1 on. Without `vectors`, the model is as it is;
//   {"do": "answers", "prompts": [...], "length": 16}
//       the most likely answers;
//   {"do": "state", "messages": [{"role": ..., "content": ...}], "output": "file"}
//       like `states`, for a conversation;
//   {"do": "chat", "messages": [...], "length": 1024, "temperature": 0.7}
//       goes on with a conversation: a line {"piece": "..."} for each part of the answer, then
//       {"end": "stop"}, or "length" or "stopped" when a line comes on the standard input before the
//       end. That line is read, and has no answer of its own.

#include <poll.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"
#include "nlohmann/json.hpp"

using json = nlohmann::json;
using Tokens = std::vector<llama_token>;

static const int SEQUENCES = 8;  // prompts that are read together
static const int BATCH = 1024;   // tokens that are read together

struct Capture {
    bool on = false;
    int layers = 0, hidden = 0;
    std::vector<int> rows;                   // of the last token of each prompt, in the batch
    std::vector<std::vector<float>> states;  // [layer][prompt * hidden]
};

static bool on_tensor(ggml_tensor * tensor, bool ask, void * data) {
    auto & capture = *static_cast<Capture *>(data);
    int layer = -1;
    if (!capture.on || std::sscanf(tensor->name, "l_out-%d", &layer) != 1 ||
        layer >= capture.layers) {
        return !ask;
    }
    if (ask) return true;
    if (tensor->type != GGML_TYPE_F32) throw std::runtime_error("the states are not float32");
    auto & states = capture.states[layer];
    for (int row : capture.rows) {
        if (row >= tensor->ne[1]) throw std::runtime_error("the prompts were not read at once");
        states.resize(states.size() + capture.hidden);
        ggml_backend_tensor_get(tensor, states.data() + states.size() - capture.hidden,
                                row * tensor->nb[1], capture.hidden * sizeof(float));
    }
    return true;
}

struct Engine {
    llama_model * model;
    llama_context * context;
    const llama_vocab * vocab;
    llama_batch batch;
    Capture capture;

    Engine(const char * path, int size) {
        ggml_backend_load_all();
        auto of_model = llama_model_default_params();
        of_model.n_gpu_layers = 99;
        model = llama_model_load_from_file(path, of_model);
        if (!model) throw std::runtime_error("the model cannot be read");
        auto of_context = llama_context_default_params();
        of_context.n_ctx = size;
        of_context.n_batch = of_context.n_ubatch = BATCH;
        of_context.n_seq_max = SEQUENCES;
        of_context.kv_unified = true;
        of_context.cb_eval = on_tensor;
        of_context.cb_eval_user_data = &capture;
        context = llama_init_from_model(model, of_context);
        if (!context) throw std::runtime_error("the context cannot be made");
        vocab = llama_model_get_vocab(model);
        batch = llama_batch_init(BATCH, 0, 1);
        capture.layers = llama_model_n_layer(model) - 1;
        capture.hidden = llama_model_n_embd(model);
    }

    Tokens tokens(const json & messages) const {
        std::vector<std::string> kept;  // what the messages point to
        size_t total = 1024;
        for (auto & message : messages) {
            for (const char * key : {"role", "content"}) {
                kept.push_back(message.at(key));
                total += kept.back().size() + 64;
            }
        }
        std::vector<llama_chat_message> chat;
        for (size_t i = 0; i < kept.size(); i += 2) {
            chat.push_back({kept[i].c_str(), kept[i + 1].c_str()});
        }
        std::string text(total, '\0');
        int size = llama_chat_apply_template(llama_model_chat_template(model, nullptr), chat.data(),
                                             chat.size(), true, text.data(), text.size());
        if (size < 0 || size > (int) text.size()) throw std::runtime_error("no chat template");
        text.resize(size);
        Tokens found(text.size() + 8);
        int count = llama_tokenize(vocab, text.data(), text.size(), found.data(), found.size(),
                                   true, true);
        if (count < 0) throw std::runtime_error("the prompt cannot be cut into tokens");
        found.resize(count);
        return found;
    }

    void add(llama_token token, int position, int sequence, bool last) {
        if (batch.n_tokens == BATCH) throw std::runtime_error("the prompts are too long");
        int i = batch.n_tokens++;
        batch.token[i] = token;
        batch.pos[i] = position;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = sequence;
        batch.logits[i] = last;
    }

    void decode() {
        if (llama_decode(context, batch) != 0) throw std::runtime_error("the model failed");
    }

    // Reads prompts from nothing, and gives the row of the last token of each one.
    std::vector<int> read(const std::vector<Tokens> & prompts) {
        llama_memory_clear(llama_get_memory(context), true);
        batch.n_tokens = 0;
        std::vector<int> rows;
        for (size_t s = 0; s < prompts.size(); s++) {
            for (size_t i = 0; i < prompts[s].size(); i++) {
                add(prompts[s][i], i, s, i + 1 == prompts[s].size());
            }
            rows.push_back(batch.n_tokens - 1);
        }
        return rows;
    }

    llama_token best(int row) {
        const float * logits = llama_get_logits_ith(context, row);
        return std::max_element(logits, logits + llama_vocab_n_tokens(vocab)) - logits;
    }

    std::vector<std::string> answers(const std::vector<Tokens> & prompts, int length) {
        auto rows = read(prompts);
        decode();
        std::vector<std::string> said(prompts.size());
        for (int step = 0; step < length; step++) {
            std::vector<llama_token> next(prompts.size(), -1);
            for (size_t s = 0; s < prompts.size(); s++) {
                if (rows[s] < 0) continue;
                llama_token token = best(rows[s]);
                rows[s] = -1;
                if (llama_vocab_is_eog(vocab, token)) continue;
                char piece[256];
                int size = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
                said[s].append(piece, std::max(size, 0));
                next[s] = token;
            }
            batch.n_tokens = 0;
            for (size_t s = 0; s < prompts.size(); s++) {
                if (next[s] < 0) continue;
                rows[s] = batch.n_tokens;
                add(next[s], prompts[s].size() + step, s, true);
            }
            if (batch.n_tokens == 0 || step + 1 == length) break;
            decode();
        }
        return said;
    }

    void states(const std::vector<Tokens> & prompts, std::ofstream & file) {
        capture.rows = read(prompts);
        capture.states.assign(capture.layers, {});
        capture.on = true;
        decode();
        llama_synchronize(context);
        capture.on = false;
        for (size_t s = 0; s < prompts.size(); s++) {
            for (auto & layer : capture.states) {
                if (layer.size() != prompts.size() * capture.hidden) {
                    throw std::runtime_error("a layer was not read");
                }
                file.write(reinterpret_cast<char *>(layer.data() + s * capture.hidden),
                           capture.hidden * sizeof(float));
            }
        }
    }

    // Reads a conversation, however long, and gives the row of its last token.
    int read_long(const Tokens & prompt, bool captured) {
        if (prompt.size() >= llama_n_ctx(context)) {
            throw std::runtime_error("the conversation is too long");
        }
        llama_memory_clear(llama_get_memory(context), true);
        for (size_t start = 0; start < prompt.size(); start += BATCH) {
            const size_t end = std::min(start + BATCH, prompt.size());
            batch.n_tokens = 0;
            for (size_t i = start; i < end; i++) add(prompt[i], i, 0, i + 1 == prompt.size());
            if (captured && end == prompt.size()) {
                capture.rows = {batch.n_tokens - 1};
                capture.states.assign(capture.layers, {});
                capture.on = true;
            }
            decode();
        }
        llama_synchronize(context);
        capture.on = false;
        return batch.n_tokens - 1;
    }

    void state(const Tokens & prompt, std::ofstream & file) {
        read_long(prompt, true);
        for (auto & layer : capture.states) {
            file.write(reinterpret_cast<char *>(layer.data()), layer.size() * sizeof(float));
        }
    }

    json chat(const Tokens & prompt, int length, float temperature) {
        int row = read_long(prompt, false);
        llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
        if (temperature > 0) {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_k(20));
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.8f, 1));
            llama_sampler_chain_add(sampler, llama_sampler_init_temp(temperature));
            llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
        } else {
            llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
        }
        std::string waiting, end = "length";
        int said = 0;
        for (size_t position = prompt.size(); said < length; position++) {
            pollfd input{0, POLLIN, 0};
            if (poll(&input, 1, 0) > 0) {
                std::string line;
                std::getline(std::cin, line);
                end = "stopped";
                break;
            }
            llama_token token = llama_sampler_sample(sampler, context, row);
            if (llama_vocab_is_eog(vocab, token)) {
                end = "stop";
                break;
            }
            said++;
            char piece[256];
            int size = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
            waiting.append(piece, std::max(size, 0));
            // A character may be cut between two tokens.
            if (size_t whole = characters(waiting)) {
                std::cout << json{{"piece", waiting.substr(0, whole)}}.dump(
                                 -1, ' ', false, json::error_handler_t::replace)
                          << std::endl;
                waiting.erase(0, whole);
            }
            if (position + 1 >= llama_n_ctx(context)) break;
            batch.n_tokens = 0;
            add(token, position, 0, true);
            decode();
            row = 0;
        }
        llama_sampler_free(sampler);
        return {{"end", end}, {"read", prompt.size()}, {"said", said}};
    }

    // The size of the start of a text that ends with a whole UTF-8 character.
    static size_t characters(const std::string & text) {
        size_t start = text.size();
        for (int back = 0; start > 0 && back < 4; back++) {
            const unsigned char byte = text[--start];
            if ((byte & 0xC0) == 0x80) continue;
            const size_t size = byte < 0x80 ? 1 : byte < 0xE0 ? 2 : byte < 0xF0 ? 3 : 4;
            return start + size <= text.size() ? text.size() : start;
        }
        return text.size();
    }

    void steer(const std::string & path) {
        std::vector<float> vectors(size_t(capture.layers) * capture.hidden);
        int failed;
        if (path.empty()) {
            failed = llama_set_adapter_cvec(context, nullptr, 0, 0, 0, 0);
        } else {
            std::ifstream file(path, std::ios::binary);
            const size_t size = vectors.size() * sizeof(float);
            if (!file.read(reinterpret_cast<char *>(vectors.data()), size)) {
                throw std::runtime_error("the vectors are too short");
            }
            failed = llama_set_adapter_cvec(context, vectors.data(), vectors.size(), capture.hidden,
                                            1, capture.layers);
        }
        if (failed) throw std::runtime_error("the model cannot be steered");
    }
};

static json obey(Engine & engine, const json & asked) {
    const std::string what = asked.at("do");
    if (what == "steer") {
        engine.steer(asked.value("vectors", ""));
        return {{"ok", true}};
    }
    if (what == "chat") {
        return engine.chat(engine.tokens(asked.at("messages")), asked.at("length"),
                           asked.at("temperature"));
    }
    std::vector<Tokens> prompts;
    for (auto & prompt : asked.value("prompts", json::array())) {
        prompts.push_back(engine.tokens({{{"role", "user"}, {"content", prompt}}}));
    }
    std::ofstream file;
    if (what == "states" || what == "state") {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(asked.at("output").get<std::string>(), std::ios::binary);
    } else if (what != "answers") {
        throw std::runtime_error("unknown command: " + what);
    }
    if (what == "state") engine.state(engine.tokens(asked.at("messages")), file);
    std::vector<std::string> said;
    for (size_t start = 0; start < prompts.size(); start += SEQUENCES) {
        std::vector<Tokens> some(prompts.begin() + start,
                                 prompts.begin() + std::min(start + SEQUENCES, prompts.size()));
        if (what == "states") {
            engine.states(some, file);
        } else {
            for (auto & answer : engine.answers(some, asked.at("length"))) said.push_back(answer);
        }
    }
    if (what == "answers") return {{"answers", said}};
    return {{"layers", engine.capture.layers}, {"hidden", engine.capture.hidden}};
}

int main(int count, char ** arguments) {
    if (count != 2 && count != 3) {
        std::cerr << "usage: engine model.gguf [tokens of context] < commands\n";
        return 2;
    }
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    try {
        Engine engine(arguments[1], count == 3 ? std::stoi(arguments[2]) : 8192);
        std::cout << json{{"ready", true}} << std::endl;
        for (std::string line; std::getline(std::cin, line);) {
            json answer;
            try {
                answer = obey(engine, json::parse(line));
            } catch (const std::exception & error) {
                answer = {{"error", error.what()}};
            }
            std::cout << answer.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
