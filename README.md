# QLoRA-CPP-Inference-Engine

## Overview
This repository contains a complete pipeline for Parameter-Efficient Fine-Tuning (PEFT) of a Large Language Model (Llama-3-8B) using QLoRA, and exporting the optimized weights for ultra-low latency C++ inference.

## Architecture & Pipeline
* **Model & Dataset:** Base model `Llama-3-8B` fine-tuned on the `yahma/alpaca-cleaned` dataset for causal language modeling.
* **Quantization:** Base weights frozen and quantized to 4-bit precision (NF4) using Unsloth and bitsandbytes to heavily optimize the GPU memory footprint.
* **LoRA Adapters:** Low-Rank Adaptation (LoRA) applied to attention matrices to train highly efficient adapter weights without catastrophic forgetting.
* **C++ Execution:** Fine-tuned adapters merged with the base model and exported to GGUF (Q4_K_M) format for seamless execution on `llama.cpp` utilizing CPU/SIMD optimizations.

## Execution
The primary training loop, formatting functions, and GGUF conversion are documented in the provided Jupyter Notebook. 

To run the inference locally via the C++ backend:
```bash
git clone [https://github.com/ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp)
cd llama.cpp
make -j
./main -m <path_to_gguf_file> -n 128 -p "User: Write a python script to reverse a linked list.\nAI:"