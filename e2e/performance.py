import argparse
import time
import torch
import numpy as np
from tqdm import tqdm
from transformers import LlamaConfig, Qwen3Config

from bit_decode import DynamicCache, StaticCache, Cache
import transformers.cache_utils
transformers.cache_utils.DynamicCache = DynamicCache
transformers.cache_utils.StaticCache = StaticCache
transformers.cache_utils.Cache = Cache

from llama import LlamaForCausalLM
from qwen3 import Qwen3ForCausalLM
from transformers import LlamaConfig, Qwen3Config, AutoTokenizer

def load_model(args):
    print(f"[BitDecoding] Loading model from: {args.model_path}")
    
    if "Qwen" in args.model_path or "qwen" in args.model_path.lower():
        config = Qwen3Config.from_pretrained(args.model_path)
        ModelClass = Qwen3ForCausalLM
    else:
        config = LlamaConfig.from_pretrained(args.model_path)
        ModelClass = LlamaForCausalLM

    config.attn_backend = args.attn_backend
    config.num_bits = args.num_bits
    config.quant_mode = args.quant_mode
    config.group_size = args.group_size
    config.residual_block_size = 128 if args.num_bits == 4 else 256
    
    model = ModelClass.from_pretrained(
        args.model_path,
        config=config,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )
    return model

def benchmark():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--context_len", type=int, default=32768)
    parser.add_argument("--decode_len", type=int, default=128)
    
    parser.add_argument("--num_bits", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=128)
    parser.add_argument("--quant_mode", type=str, default="k-channel")
    parser.add_argument("--attn_backend", type=str, default="bit_decoding")
    
    args = parser.parse_args()

    model = load_model(args)
    device = model.device
    dtype = model.dtype
    hidden_size = model.config.hidden_size

    print(f"--- Starting Benchmark (BitDecoding {args.num_bits}-bit) ---")
    print(f"Context: {args.context_len}, Decode: {args.decode_len}")

    print("Warming up...")
    dummy_input = torch.randn(1, 128, hidden_size, dtype=dtype, device=device)
    model(inputs_embeds=dummy_input)
    torch.cuda.synchronize()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # 1. Prefill (Context Processing)
    inputs_embeds = torch.randn(1, args.context_len, hidden_size, dtype=dtype, device=device)
    
    torch.cuda.synchronize()
    t_prefill_start = time.perf_counter()
    
    out = model(inputs_embeds=inputs_embeds, use_cache=True)
    
    torch.cuda.synchronize()
    prefill_time = time.perf_counter() - t_prefill_start
    
    past_key_values = out.past_key_values

    # 2. Decoding (Token Generation Loop)
    decode_input = torch.randn(1, 1, hidden_size, dtype=dtype, device=device)
    
    torch.cuda.synchronize()
    t_decode_start = time.perf_counter()
    
    for _ in tqdm(range(args.decode_len), desc="Decoding"):
        out = model(
            inputs_embeds=decode_input,
            past_key_values=past_key_values,
            use_cache=True
        )
        past_key_values = out.past_key_values
        
    torch.cuda.synchronize()
    decode_time = time.perf_counter() - t_decode_start

    tokens_per_sec = args.decode_len / decode_time
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print("\n" + "="*40)
    print(f"Algorithm:      BitDecoding ({args.num_bits}-bit)")
    print(f"Decode TPS:     {tokens_per_sec:.2f} tokens/s")
    print(f"Decode Latency: {decode_time*1000:.2f} ms (Total)")
    print(f"Peak Memory:    {peak_mem:.2f} GB")
    print("="*40 + "\n")

if __name__ == "__main__":
    benchmark()