"""
Activation-Aware AWQ + Unquantized KV Cache Experiment.

Chiến lược: AWQ 4-bit quantized WEIGHTS + FP16 unquantized KV CACHE + SDPA attention.
    - Weights: 4-bit (giảm ~75% memory so với FP16)
    - KV Cache: Giữ nguyên FP16 (bảo toàn chất lượng attention)
    - Attention: SDPA (scaled_dot_product_attention — tiled, memory-efficient)

Model: TheBloke/Meta-Llama-3-8B-Instruct-AWQ (~5GB VRAM cho weights)

So sánh:
    1. AWQ + SDPA (strategy chính)
    2. AWQ + eager attention (baseline cho AWQ)
    3. Ước lượng Full FP16 (nếu đủ VRAM, hoặc chỉ tính toán lý thuyết)

Cách chạy:
    python experiment_awq_unquantized_cache.py
    python experiment_awq_unquantized_cache.py --num_samples 5 --max_new_tokens 100
    python experiment_awq_unquantized_cache.py --model TheBloke/Meta-Llama-3-8B-Instruct-AWQ --compile
"""

import argparse
import gc
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import torch

current_dir = os.path.abspath(os.path.dirname(__file__))


# ─── KV Cache Formula ────────────────────────────────────────────────────────
def calc_kv_cache_per_token(num_layers, num_kv_heads, head_dim, precision_bytes=2):
    """KV cache size per token (bytes) = 2 * num_layers * (num_kv_heads * head_dim) * precision_bytes"""
    return 2 * num_layers * (num_kv_heads * head_dim) * precision_bytes


def bytes_to_human(b):
    if b < 1024**2:
        return f"{b/1024:.2f} KB"
    elif b < 1024**3:
        return f"{b/(1024**2):.2f} MB"
    return f"{b/(1024**3):.2f} GB"


# ─── Test Prompts ─────────────────────────────────────────────────────────────
TEST_PROMPTS = [
    {
        "name": "QA - Research",
        "prompt": "What is the key innovation of Squeezed Attention for accelerating LLM inference? Explain in detail.",
    },
    {
        "name": "QA - Technical",
        "prompt": "Explain the difference between Multi-Head Attention (MHA), Grouped-Query Attention (GQA), and Multi-Query Attention (MQA). What are the tradeoffs?",
    },
    {
        "name": "Summarization",
        "prompt": "Summarize the following in 3 bullet points: KV cache is a critical bottleneck in LLM inference. As sequence length grows, KV cache grows linearly, consuming significant GPU memory. Techniques like quantization, pruning, and paging have been proposed to manage KV cache efficiently. AWQ quantizes model weights while keeping KV cache in high precision to maintain output quality.",
    },
    {
        "name": "Code Generation",
        "prompt": "Write a Python function that computes the KV cache size in bytes given num_layers, num_heads, head_dim, seq_length, and precision_bytes. Include docstring.",
    },
    {
        "name": "Long Context",
        "prompt": "The transformer architecture consists of multiple layers, each containing self-attention and feed-forward networks. " * 20 + "\n\nBased on the above context, what is the main component of a transformer layer?",
    },
]


# ─── Model Loading ────────────────────────────────────────────────────────────
def load_awq_model(model_id, attn_implementation="sdpa", device="cuda:0", use_bnb_4bit=False):
    """
    Load model với tùy chọn FP16 KV cache.
    
    - Nếu là AWQ model: Tự động load 4-bit weights.
    - Nếu là FP16 model (như LLaMA-2-7B-32K) + use_bnb_4bit=True: Load 4-bit weights on-the-fly qua bitsandbytes.
    - KV cache luôn là FP16 (torch_dtype=torch.float16).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print(f"  Loading model: {model_id}")
    print(f"  Attention: {attn_implementation}")
    print(f"  KV cache precision: FP16 (unquantized)")
    
    kwargs = {
        "torch_dtype": torch.float16,
        "device_map": {"": device},
        "attn_implementation": attn_implementation,
    }
    
    if use_bnb_4bit:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False,
        )
        kwargs["quantization_config"] = bnb_config
        print(f"  Weight precision: BitsAndBytes 4-bit on-the-fly")
    else:
        print(f"  Weight precision: Default (AWQ if available, else original precision)")
    
    t0 = time.time()
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    
    load_time = time.time() - t0
    
    # Kiểm tra quantization
    is_quantized = hasattr(model.config, 'quantization_config')
    quant_method = "none"
    if is_quantized:
        qconfig = model.config.quantization_config
        quant_method = getattr(qconfig, 'quant_method', 'unknown')
        if quant_method == "unknown" and use_bnb_4bit:
            quant_method = "bitsandbytes"
        bits = getattr(qconfig, 'bits', '4' if use_bnb_4bit else '?')
        print(f"  ✅ Quantization: {quant_method} ({bits}-bit)")
    else:
        print(f"  ⚠️  Model không có quantization config — có thể là full precision")
    
    model.eval()
    
    return model, tokenizer, load_time, quant_method


def get_model_kv_info(model):
    """Trích xuất thông tin KV cache từ model config."""
    config = model.config
    num_layers = config.num_hidden_layers
    num_attention_heads = config.num_attention_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_attention_heads)
    head_dim = config.hidden_size // num_attention_heads
    
    return {
        "num_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "hidden_size": config.hidden_size,
    }


# ─── Benchmark ────────────────────────────────────────────────────────────────
def benchmark_generation(model, tokenizer, prompt, max_new_tokens=50, device="cuda:0"):
    """Đo latency và memory cho một prompt."""
    input_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(device)
    seq_len = input_ids.shape[1]
    
    # Warmup
    with torch.no_grad():
        _ = model.generate(input_ids, max_new_tokens=1, use_cache=True, do_sample=False)
    
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)
    
    # Measure
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            input_ids, 
            max_new_tokens=max_new_tokens, 
            use_cache=True,
            do_sample=False,
        )
    torch.cuda.synchronize()
    total_time = time.perf_counter() - t0
    
    peak_mem = torch.cuda.max_memory_allocated(device)
    actual_gen = outputs.shape[1] - seq_len
    output_text = tokenizer.decode(outputs[0][seq_len:], skip_special_tokens=True)
    
    # Prefill estimate (1 token)
    torch.cuda.synchronize()
    t_prefill = time.perf_counter()
    with torch.no_grad():
        _ = model.generate(input_ids, max_new_tokens=1, use_cache=True, do_sample=False)
    torch.cuda.synchronize()
    prefill_time = time.perf_counter() - t_prefill
    
    gen_per_token = (total_time - prefill_time) / max(actual_gen - 1, 1) if actual_gen > 1 else (total_time - prefill_time)
    
    del input_ids, outputs
    torch.cuda.empty_cache()
    
    return {
        "input_tokens": seq_len,
        "generated_tokens": actual_gen,
        "prefill_ms": prefill_time * 1000,
        "gen_per_token_ms": gen_per_token * 1000,
        "total_time_s": total_time,
        "peak_vram_mb": peak_mem / (1024**2),
        "cache_vram_mb": (peak_mem - base_mem) / (1024**2),
        "output_text": output_text,
    }


# ─── Main Experiment ─────────────────────────────────────────────────────────
def run_experiment(args):
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    
    print(f"\n{'═' * 70}")
    print(f"  ACTIVATION-AWARE AWQ + UNQUANTIZED KV CACHE EXPERIMENT")
    print(f"{'═' * 70}")
    print(f"  Model:        {args.model}")
    print(f"  Strategy:     AWQ 4-bit weights + FP16 KV cache + SDPA")
    print(f"  Device:       {device}")
    print(f"  Max tokens:   {args.max_new_tokens}")
    print(f"  Num samples:  {args.num_samples}")
    print(f"{'═' * 70}")
    
    configs = [
        {"name": "AWQ + SDPA (chính)", "attn": "sdpa"},
        {"name": "AWQ + Eager (baseline)", "attn": "eager"},
    ]
    
    all_results = {}
    
    for cfg in configs:
        print(f"\n{'─' * 70}")
        print(f"  CONFIG: {cfg['name']}")
        print(f"{'─' * 70}")
        
        try:
            model, tokenizer, load_time, quant_method = load_awq_model(
                args.model, cfg["attn"], device, use_bnb_4bit=args.use_bnb_4bit
            )
        except Exception as e:
            print(f"  ❌ Lỗi load model: {e}")
            print(f"  ➡️  Đảm bảo đã cài: pip install autoawq")
            continue
        
        # KV Cache info
        kv_info = get_model_kv_info(model)
        per_token = calc_kv_cache_per_token(
            kv_info["num_layers"], kv_info["num_kv_heads"],
            kv_info["head_dim"], precision_bytes=2
        )
        
        print(f"\n  ┌─── KV Cache Info ─────────────────────────────────┐")
        print(f"  │ Layers: {kv_info['num_layers']}, KV Heads: {kv_info['num_kv_heads']}, Head Dim: {kv_info['head_dim']}")
        print(f"  │ KV per token: {bytes_to_human(per_token)} (FP16, unquantized)")
        
        if kv_info['num_kv_heads'] < kv_info['num_attention_heads']:
            ratio = kv_info['num_attention_heads'] // kv_info['num_kv_heads']
            savings = (1 - kv_info['num_kv_heads'] / kv_info['num_attention_heads']) * 100
            print(f"  │ GQA ratio: {ratio}:1 → KV savings: {savings:.0f}%")
        
        # Ước lượng memory breakdown
        model_params = sum(p.numel() for p in model.parameters())
        # AWQ 4-bit: ~0.5 byte per param
        weight_mem = model_params * 0.5 / (1024**2)
        print(f"  │ Weight memory (AWQ 4-bit): ~{weight_mem:.0f} MB")
        print(f"  │ Model load time: {load_time:.2f}s")
        print(f"  └────────────────────────────────────────────────────┘")
        
        # Compile nếu cần
        if args.compile:
            print(f"  ⏳ Compiling model with torch.compile...")
            model = torch.compile(model, mode="reduce-overhead")
        
        # Run benchmarks
        prompts = TEST_PROMPTS[:args.num_samples]
        results = []
        
        for i, p in enumerate(prompts):
            print(f"\n  📝 Sample {i+1}/{len(prompts)}: {p['name']}")
            result = benchmark_generation(model, tokenizer, p["prompt"], args.max_new_tokens, device)
            result["prompt_name"] = p["name"]
            results.append(result)
            
            print(f"     Input: {result['input_tokens']} tokens → Generated: {result['generated_tokens']} tokens")
            print(f"     Prefill: {result['prefill_ms']:.2f} ms | Gen/token: {result['gen_per_token_ms']:.2f} ms")
            print(f"     Peak VRAM: {result['peak_vram_mb']:.1f} MB | Cache VRAM: {result['cache_vram_mb']:.1f} MB")
            print(f"     Output: {result['output_text'][:100]}...")
        
        # Aggregate
        avg_prefill = sum(r["prefill_ms"] for r in results) / len(results)
        avg_gen = sum(r["gen_per_token_ms"] for r in results) / len(results)
        avg_vram = sum(r["peak_vram_mb"] for r in results) / len(results)
        avg_cache = sum(r["cache_vram_mb"] for r in results) / len(results)
        
        all_results[cfg["name"]] = {
            "config": cfg,
            "kv_info": kv_info,
            "kv_per_token_bytes": per_token,
            "load_time_s": load_time,
            "quant_method": quant_method,
            "avg_prefill_ms": avg_prefill,
            "avg_gen_per_token_ms": avg_gen,
            "avg_peak_vram_mb": avg_vram,
            "avg_cache_vram_mb": avg_cache,
            "samples": results,
        }
        
        # Cleanup
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    
    # ─── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'═' * 90}")
    print(f"  BẢNG TỔNG KẾT: ACTIVATION-AWARE AWQ EXPERIMENT")
    print(f"{'═' * 90}")
    
    header = f"  {'Config':<28} {'Prefill (ms)':>12} {'Gen/tok (ms)':>13} {'Peak VRAM':>12} {'Cache VRAM':>12}"
    print(header)
    print(f"  {'─' * 80}")
    
    for name, data in all_results.items():
        print(f"  {name:<28} {data['avg_prefill_ms']:>9.2f} ms {data['avg_gen_per_token_ms']:>10.2f} ms "
              f"{data['avg_peak_vram_mb']:>9.1f} MB {data['avg_cache_vram_mb']:>9.1f} MB")
    
    # Speedup nếu có cả 2 configs
    names = list(all_results.keys())
    if len(names) >= 2:
        main = all_results[names[0]]
        base = all_results[names[1]]
        
        speedup_prefill = base["avg_prefill_ms"] / main["avg_prefill_ms"] if main["avg_prefill_ms"] > 0 else 0
        speedup_gen = base["avg_gen_per_token_ms"] / main["avg_gen_per_token_ms"] if main["avg_gen_per_token_ms"] > 0 else 0
        vram_saving = base["avg_peak_vram_mb"] - main["avg_peak_vram_mb"]
        
        print(f"\n  📊 SDPA vs Eager:")
        print(f"     Prefill speedup:  {speedup_prefill:.2f}x")
        print(f"     Gen/tok speedup:  {speedup_gen:.2f}x")
        print(f"     VRAM saving:      {vram_saving:+.1f} MB")
    
    # Full FP16 theoretical comparison
    if all_results:
        first = list(all_results.values())[0]
        kv = first["kv_info"]
        fp16_weight_mem = sum(1 for _ in range(1)) * 2  # placeholder
        # LLaMA-3-8B FP16: ~16GB weights
        fp16_estimate = kv["hidden_size"] * 2 * 8e9 / kv["hidden_size"] / (1024**2)  # rough ~16GB
        awq_weight = first.get("avg_peak_vram_mb", 0) - first.get("avg_cache_vram_mb", 0)
        
        print(f"\n  📊 Memory Analysis:")
        print(f"     AWQ weight memory:      ~{awq_weight:.0f} MB (4-bit)")
        print(f"     Full FP16 would be:     ~16,000 MB (16-bit)")
        print(f"     Weight savings (AWQ):   ~{(1 - awq_weight/16000)*100:.0f}%")
        print(f"     KV cache per token:     {bytes_to_human(first['kv_per_token_bytes'])} (FP16, unquantized)")
        
        for seq_len in [1024, 4096, 8192]:
            total_kv = first["kv_per_token_bytes"] * seq_len
            print(f"     KV cache @ {seq_len:>5} tokens: {bytes_to_human(total_kv)}")
    
    print(f"\n  🔑 Key Insight:")
    print(f"     AWQ giữ weights nhẹ (4-bit) nhưng KV cache vẫn FP16 →")
    print(f"     Chất lượng attention tốt hơn khi quantize cả cache (e.g., INT8 KV).")
    print(f"     SDPA cung cấp tiled attention → giảm memory overhead cho attention.")
    print(f"{'═' * 90}")
    
    # Save results
    if args.output:
        output = {
            "experiment": "activation_aware_awq_unquantized_cache",
            "model": args.model,
            "compile": args.compile,
            "results": {k: {kk: vv for kk, vv in v.items() if kk != "samples"} 
                       for k, v in all_results.items()},
            "samples": {k: v["samples"] for k, v in all_results.items()},
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"\n  📁 Kết quả đã lưu: {args.output}")


def main():
    parser = argparse.ArgumentParser(
        description="Activation-Aware AWQ + Unquantized KV Cache Experiment"
    )
    parser.add_argument("--model", type=str, 
                        default="TheBloke/Meta-Llama-3-8B-Instruct-AWQ",
                        help="AWQ model ID")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--num_samples", type=int, default=3,
                        help="Số test prompts")
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--compile", action="store_true",
                        help="Áp dụng torch.compile")
    parser.add_argument("--use_bnb_4bit", action="store_true",
                        help="Dùng bitsandbytes để lượng tử hóa 4-bit nếu model chưa lượng tử hóa")
    parser.add_argument("--output", type=str, 
                        default="results_awq_experiment.json")
    args = parser.parse_args()
    
    if not torch.cuda.is_available():
        print("❌ CUDA không khả dụng. Cần GPU để chạy experiment này.")
        sys.exit(1)
    
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {vram_gb:.1f} GB")
    
    run_experiment(args)


if __name__ == "__main__":
    main()
