# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

# The version of llama.cpp that the engine is written for.
LLAMA_CPP := 6a72ead811

.PHONY: engine serve test

engine: build/llama.cpp/build/bin/libllama.so ## Build what runs the GGUF models, with Vulkan
	g++ -std=c++17 -O2 -Wno-deprecated-declarations engine/engine.cpp -o build/engine \
		-Ibuild/llama.cpp/include -Ibuild/llama.cpp/ggml/include -Ibuild/llama.cpp/vendor \
		-Lbuild/llama.cpp/build/bin -lllama -lggml -lggml-base \
		-Wl,-rpath,$(CURDIR)/build/llama.cpp/build/bin

build/llama.cpp/build/bin/libllama.so:
	test -d build/llama.cpp || git clone https://github.com/ggml-org/llama.cpp build/llama.cpp
	git -C build/llama.cpp checkout --quiet $(LLAMA_CPP)
	cmake -S build/llama.cpp -B build/llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
		-DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
	cmake --build build/llama.cpp/build --parallel --target llama

serve: ## Serve GGUF=path on this computer (http://127.0.0.1:8080)
	uv run serve.py $(GGUF)

test: ## Run the tests, without downloading a model
	uv run pytest
