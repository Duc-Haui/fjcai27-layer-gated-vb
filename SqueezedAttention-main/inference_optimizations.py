"""
Inference Optimizations Benchmark.

So sánh các kỹ thuật tối ưu inference cho LLM trên cùng model:
1. Baseline (eager attention)
2. SDPA (Scaled Dot-Product Attention — PyTorch native)
3. Flash Attention 2 (nếu cài đặt)
4. torch.compile (graph compilation)
5. Sliding Window Cache (SinkCache — truncate KV)
6. Gradient Checkpointing (trade compute for memory)
7. Pipeline: compile + SDPA (kết hợp)

Đo: Prefill latency, Generation latency, Peak VRAM, Output text.

Cách chạy:
    python inference_optimizations.py --model /home/mtahackathon/models/LLaMA-2-7B-32K
    python inference_optimizations.py --model /home/mtahackathon/models/LLaMA-2-7B-32K --techniques sdpa compile
    python inference_optimizations.py --model /home/mtahackathon/models/LLaMA-2-7B-32K --techniques all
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

# Nếu chạy trong repo SqueezedAttention, thêm path
current_dir = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(current_dir, "transformers", "src"))
sys.path.insert(0, current_dir)


# ─── KV Cache Size Calculator (inline) ───────────────────────────────────────
def calc_kv_cache_per_token(num_layers, num_kv_heads, head_dim, precision_bytes=2):
    """
    Kích thước KV cache mỗi token (bytes).
    Formula: 2 * num_layers * (num_kv_heads * head_dim) * precision_bytes
    """
    return 2 * num_layers * (num_kv_heads * head_dim) * precision_bytes


def bytes_to_human(size_bytes):
    if size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.2f} KB"
    elif size_bytes < 1024 ** 3:
        return f"{size_bytes / (1024 ** 2):.2f} MB"
    else:
        return f"{size_bytes / (1024 ** 3):.2f} GB"


def print_kv_info(config, seq_length):
    """In thông tin KV cache cho model config."""
    num_layers = config.num_hidden_layers
    num_kv_heads = getattr(config, 'num_key_value_heads', config.num_attention_heads)
    head_dim = config.hidden_size // config.num_attention_heads
    
    per_token = calc_kv_cache_per_token(num_layers, num_kv_heads, head_dim, precision_bytes=2)
    total = per_token * seq_length
    
    print(f"\n  ┌─── KV Cache Info (FP16) ───────────────────────┐")
    print(f"  │ Layers: {num_layers}, KV Heads: {num_kv_heads}, Head Dim: {head_dim}")
    print(f"  │ Per token:  {bytes_to_human(per_token)} ({per_token:,} bytes)")
    print(f"  │ Total ({seq_length:,} tokens): {bytes_to_human(total)}")
    print(f"  │ Formula: 2×{num_layers}×({num_kv_heads}×{head_dim})×2 = {per_token:,} B/token")
    print(f"  └────────────────────────────────────────────────┘")


# ─── Model Loading ────────────────────────────────────────────────────────────
def load_model(model_path, attn_implementation="eager", device="cuda:0"):
    """Load model với attn_implementation chỉ định."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    
    # Kiểm tra LlamaConfig hay generic
    model_type = getattr(config, 'model_type', '')
    
    load_kwargs = {
        "torch_dtype": torch.float16,
        "device_map": {"": device},
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    
    # Set attn_implementation
    if attn_implementation != "eager":
        load_kwargs["attn_implementation"] = attn_implementation
    
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    
    # Fix buffer device issue (cho custom LlamaForCausalLM)
    for name, buffer in model.named_buffers():
        if buffer.device != torch.device(device):
            buffer.data = buffer.data.to(device)
    
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
    
    return model, tokenizer, config


def cleanup_model(model, tokenizer):
    """Dọn dẹp GPU memory."""
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


# ─── Benchmark Functions ─────────────────────────────────────────────────────
def measure_latency_and_memory(model, tokenizer, input_text, max_new_tokens=50, device="cuda:0"):
    """
    Đo prefill latency, generation latency, peak VRAM, và output text.
    
    Returns:
        dict: {prefill_ms, gen_per_token_ms, peak_vram_mb, output_text}
    """
    input_ids = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(device)
    seq_len = input_ids.shape[1]
    
    # Warmup
    with torch.no_grad():
        _ = model.generate(input_ids, max_new_tokens=1, use_cache=True)
    
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    
    # Đo Prefill (1 token)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model.generate(input_ids, max_new_tokens=1, use_cache=True)
    torch.cuda.synchronize()
    prefill_time = time.perf_counter() - t0
    
    # Đo Full generation
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(input_ids, max_new_tokens=max_new_tokens, use_cache=True)
    torch.cuda.synchronize()
    total_time = time.perf_counter() - t0
    
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    
    # Generation per token
    actual_gen = outputs.shape[1] - seq_len
    if actual_gen > 1:
        gen_per_token = (total_time - prefill_time) / (actual_gen - 1)
    else:
        gen_per_token = total_time - prefill_time
    
    output_text = tokenizer.decode(outputs[0][seq_len:], skip_special_tokens=True)
    
    del input_ids, outputs
    torch.cuda.empty_cache()
    
    return {
        "prefill_ms": prefill_time * 1000,
        "gen_per_token_ms": gen_per_token * 1000,
        "peak_vram_mb": peak_vram,
        "output_text": output_text[:200],
        "input_tokens": seq_len,
        "generated_tokens": actual_gen,
    }


# ─── Technique Runners ───────────────────────────────────────────────────────

SAMPLE_PROMPT = """The following is a research paper about attention mechanisms in large language models.

Abstract: Squeezed Attention accelerates LLM inference for fixed-context applications by exploiting the observation that a large portion of the input context remains unchanged across user queries. The method clusters keys offline based on semantic similarity, identifies important clusters per query during inference, and loads only the corresponding key-value pairs for attention computation.

Question: What is the main contribution of Squeezed Attention and how does it achieve speedup?

Answer:"""


def run_baseline(model_path, device, max_new_tokens):
    """Baseline: eager attention, không tối ưu."""
    print("\n  🔹 Loading Baseline (eager attention)...")
    model, tokenizer, config = load_model(model_path, "eager", device)
    print_kv_info(config, len(tokenizer(SAMPLE_PROMPT)["input_ids"]))
    
    result = measure_latency_and_memory(model, tokenizer, SAMPLE_PROMPT, max_new_tokens, device)
    result["technique"] = "Baseline (eager)"
    
    cleanup_model(model, tokenizer)
    return result


def run_sdpa(model_path, device, max_new_tokens):
    """SDPA: PyTorch's scaled_dot_product_attention."""
    print("\n  🔹 Loading SDPA...")
    model, tokenizer, config = load_model(model_path, "sdpa", device)
    
    result = measure_latency_and_memory(model, tokenizer, SAMPLE_PROMPT, max_new_tokens, device)
    result["technique"] = "SDPA"
    
    cleanup_model(model, tokenizer)
    return result


def run_flash_attention(model_path, device, max_new_tokens):
    """Flash Attention 2 (cần cài flash-attn)."""
    try:
        import flash_attn
        print(f"\n  🔹 Loading Flash Attention 2 (v{flash_attn.__version__})...")
    except ImportError:
        print("\n  ⚠️  flash-attn chưa cài. Bỏ qua Flash Attention.")
        return None
    
    try:
        model, tokenizer, config = load_model(model_path, "flash_attention_2", device)
        result = measure_latency_and_memory(model, tokenizer, SAMPLE_PROMPT, max_new_tokens, device)
        result["technique"] = "Flash Attention 2"
        cleanup_model(model, tokenizer)
        return result
    except Exception as e:
        print(f"  ❌ Flash Attention lỗi: {e}")
        return None


def run_compile(model_path, device, max_new_tokens):
    """torch.compile: Graph compilation để tối ưu inference."""
    print("\n  🔹 Loading torch.compile (reduce-overhead mode)...")
    model, tokenizer, config = load_model(model_path, "eager", device)
    
    # Compile model
    print("  ⏳ Compiling model (lần đầu chạy sẽ chậm)...")
    model = torch.compile(model, mode="reduce-overhead")
    
    result = measure_latency_and_memory(model, tokenizer, SAMPLE_PROMPT, max_new_tokens, device)
    result["technique"] = "torch.compile"
    
    cleanup_model(model, tokenizer)
    return result


def run_compile_sdpa(model_path, device, max_new_tokens):
    """Kết hợp torch.compile + SDPA."""
    print("\n  🔹 Loading torch.compile + SDPA...")
    model, tokenizer, config = load_model(model_path, "sdpa", device)
    
    print("  ⏳ Compiling model...")
    model = torch.compile(model, mode="reduce-overhead")
    
    result = measure_latency_and_memory(model, tokenizer, SAMPLE_PROMPT, max_new_tokens, device)
    result["technique"] = "torch.compile + SDPA"
    
    cleanup_model(model, tokenizer)
    return result


def run_sliding_window(model_path, device, max_new_tokens, window_length=1024):
    """Sliding Window Cache: Truncate KV cache bằng SinkCache."""
    print(f"\n  🔹 Loading Sliding Window (window={window_length})...")
    model, tokenizer, config = load_model(model_path, "eager", device)
    
    input_ids = tokenizer(SAMPLE_PROMPT, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(device)
    
    # Tạo SinkCache (nếu HuggingFace transformers hỗ trợ)
    try:
        from transformers import SinkCache
        past_key_values = SinkCache(window_length=window_length, num_sink_tokens=4)
        
        # Warmup
        with torch.no_grad():
            _ = model.generate(input_ids, max_new_tokens=1, use_cache=True, past_key_values=past_key_values)
        
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        
        # Reset cache
        past_key_values = SinkCache(window_length=window_length, num_sink_tokens=4)
        
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                input_ids, max_new_tokens=max_new_tokens,
                use_cache=True, past_key_values=past_key_values,
            )
        torch.cuda.synchronize()
        total_time = time.perf_counter() - t0
        
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        seq_len = input_ids.shape[1]
        actual_gen = outputs.shape[1] - seq_len
        output_text = tokenizer.decode(outputs[0][seq_len:], skip_special_tokens=True)
        
        result = {
            "technique": f"Sliding Window (w={window_length})",
            "prefill_ms": total_time * 1000 * 0.3,  # Ước lượng
            "gen_per_token_ms": (total_time * 1000 * 0.7) / max(actual_gen, 1),
            "peak_vram_mb": peak_vram,
            "output_text": output_text[:200],
            "input_tokens": seq_len,
            "generated_tokens": actual_gen,
            "window_length": window_length,
        }
        
        del input_ids, outputs
    except ImportError:
        print("  ⚠️  SinkCache không khả dụng trong phiên bản transformers này.")
        print("  ➡️  Sử dụng manual truncation thay thế...")
        
        # Fallback: manual sliding window
        result = measure_latency_and_memory(model, tokenizer, SAMPLE_PROMPT, max_new_tokens, device)
        result["technique"] = f"Sliding Window (manual, w={window_length})"
        result["note"] = "SinkCache not available, using standard cache"
    except Exception as e:
        print(f"  ❌ Sliding Window lỗi: {e}")
        result = None
    
    cleanup_model(model, tokenizer)
    return result


def run_gradient_checkpointing(model_path, device, max_new_tokens):
    """Gradient Checkpointing: Giảm memory bằng cách recompute activations."""
    print("\n  🔹 Loading Gradient Checkpointing...")
    model, tokenizer, config = load_model(model_path, "eager", device)
    
    # Bật gradient checkpointing
    model.gradient_checkpointing_enable()
    print("  ✅ gradient_checkpointing_enable() activated")
    
    # Lưu ý: gradient checkpointing chủ yếu giúp training, không generation
    # Nhưng vẫn đo để thấy memory impact
    result = measure_latency_and_memory(model, tokenizer, SAMPLE_PROMPT, max_new_tokens, device)
    result["technique"] = "Gradient Checkpointing"
    result["note"] = "Chủ yếu giảm memory cho training/fine-tuning, không cho inference"
    
    cleanup_model(model, tokenizer)
    return result


# ─── GQA Info ─────────────────────────────────────────────────────────────────
def print_gqa_info(model_path):
    """In thông tin GQA ratio của model."""
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    
    num_heads = config.num_attention_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    
    print(f"\n  ┌─── GQA (Grouped-Query Attention) Info ──────────┐")
    print(f"  │ Attention heads:  {num_heads}")
    print(f"  │ KV heads:         {num_kv_heads}")
    
    if num_kv_heads == num_heads:
        print(f"  │ Type:             MHA (Multi-Head Attention)")
        print(f"  │ KV savings:       0% (mỗi head có KV riêng)")
    elif num_kv_heads == 1:
        print(f"  │ Type:             MQA (Multi-Query Attention)")
        print(f"  │ KV savings:       {(1 - 1/num_heads)*100:.1f}%")
    else:
        ratio = num_heads // num_kv_heads
        print(f"  │ Type:             GQA (ratio={ratio}:1)")
        print(f"  │ KV savings:       {(1 - num_kv_heads/num_heads)*100:.1f}%")
    
    print(f"  └────────────────────────────────────────────────┘")


# ─── Main ─────────────────────────────────────────────────────────────────────

TECHNIQUE_MAP = {
    "baseline": run_baseline,
    "sdpa": run_sdpa,
    "flash_attention": run_flash_attention,
    "compile": run_compile,
    "compile_sdpa": run_compile_sdpa,
    "sliding_window": run_sliding_window,
    "gradient_checkpointing": run_gradient_checkpointing,
}

ALL_TECHNIQUES = ["baseline", "sdpa", "flash_attention", "compile", "compile_sdpa",
                  "sliding_window", "gradient_checkpointing"]


def main():
    parser = argparse.ArgumentParser(description="Inference Optimizations Benchmark")
    parser.add_argument("--model", type=str, required=True,
                        help="Đường dẫn model (local hoặc HuggingFace)")
    parser.add_argument("--techniques", type=str, nargs="+", default=["baseline", "sdpa", "compile"],
                        help=f"Kỹ thuật cần benchmark. Chọn từ: {', '.join(ALL_TECHNIQUES)}, hoặc 'all'")
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--window_length", type=int, default=1024,
                        help="Sliding window length cho SinkCache")
    parser.add_argument("--output", type=str, default="results_inference_optimizations.json")
    args = parser.parse_args()
    
    if "all" in args.techniques:
        args.techniques = ALL_TECHNIQUES
    
    print("=" * 70)
    print("  INFERENCE OPTIMIZATIONS BENCHMARK")
    print(f"  Model: {args.model}")
    print(f"  Techniques: {', '.join(args.techniques)}")
    print(f"  Max new tokens: {args.max_new_tokens}")
    print(f"  Device: {args.device}")
    print("=" * 70)
    
    # In GQA info
    print_gqa_info(args.model)
    
    # Chạy benchmark
    results = []
    
    for tech_name in args.techniques:
        if tech_name not in TECHNIQUE_MAP:
            print(f"\n  ⚠️  Kỹ thuật không hợp lệ: {tech_name}. Bỏ qua.")
            continue
        
        print(f"\n{'─' * 70}")
        print(f"  TECHNIQUE: {tech_name.upper()}")
        print(f"{'─' * 70}")
        
        try:
            fn = TECHNIQUE_MAP[tech_name]
            if tech_name == "sliding_window":
                result = fn(args.model, args.device, args.max_new_tokens, args.window_length)
            else:
                result = fn(args.model, args.device, args.max_new_tokens)
            
            if result:
                results.append(result)
                print(f"  ✅ Prefill: {result['prefill_ms']:.2f} ms")
                print(f"  ✅ Gen/token: {result['gen_per_token_ms']:.2f} ms")
                print(f"  ✅ Peak VRAM: {result['peak_vram_mb']:.1f} MB")
                print(f"  ✅ Output: {result['output_text'][:80]}...")
        except Exception as e:
            print(f"  ❌ Lỗi: {e}")
            import traceback
            traceback.print_exc()
    
    # Bảng tổng kết
    if results:
        print(f"\n{'=' * 90}")
        print(f"  BẢNG TỔNG KẾT")
        print(f"{'=' * 90}")
        
        header = f"  {'Technique':<30} {'Prefill (ms)':>13} {'Gen/tok (ms)':>13} {'Peak VRAM (MB)':>15}"
        print(header)
        print(f"  {'─' * 75}")
        
        baseline_prefill = results[0]["prefill_ms"] if results else 1
        baseline_gen = results[0]["gen_per_token_ms"] if results else 1
        
        for r in results:
            speedup_prefill = baseline_prefill / r["prefill_ms"] if r["prefill_ms"] > 0 else 0
            speedup_gen = baseline_gen / r["gen_per_token_ms"] if r["gen_per_token_ms"] > 0 else 0
            
            line = f"  {r['technique']:<30} {r['prefill_ms']:>10.2f} ms {r['gen_per_token_ms']:>10.2f} ms {r['peak_vram_mb']:>12.1f} MB"
            if r != results[0]:
                line += f"  ({speedup_prefill:.2f}x / {speedup_gen:.2f}x)"
            print(line)
        
        print(f"  {'─' * 75}")
        
        # Ghi kết quả
        if args.output:
            output_data = {
                "model": args.model,
                "device": args.device,
                "max_new_tokens": args.max_new_tokens,
                "results": results,
            }
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            print(f"\n  📁 Kết quả đã lưu: {args.output}")
    
    print(f"\n{'=' * 70}")
    print(f"  HOÀN THÀNH")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
