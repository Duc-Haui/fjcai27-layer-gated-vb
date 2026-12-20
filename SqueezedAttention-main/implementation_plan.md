# KV Cache Optimization, Inference Acceleration & AWQ Experiment

## Background

The SqueezedAttention project currently focuses on KV cache pruning via offline key clustering. This plan adds three complementary optimizations:

1. **KV cache size calculator + `torch.compile`** — give users a clear formula-based estimate and compile the model graph for faster inference
2. **Multi-technique inference improvements** — integrate SDPA, flash attention, sliding window cache, GQA, vLLM serving, and gradient checkpointing into the project
3. **Activation-aware AWQ experiment** — benchmark an AWQ-quantized Llama-3-8B model with unquantized FP16 KV cache and SDPA attention

---

## User Review Required

> [!IMPORTANT]
> **Primary model**: Tất cả thực nghiệm sẽ sử dụng **LLaMA-2-7B-32K** tại `/home/mtahackathon/models/LLaMA-2-7B-32K`. AWQ experiment là track so sánh bổ sung.

> [!IMPORTANT]
> **AWQ model dependency**: Experiment AWQ sử dụng `TheBloke/Meta-Llama-3-8B-Instruct-AWQ` — cần cài `autoawq` và ~5GB VRAM cho 4-bit weights.

> [!WARNING]
> **`torch.compile` compatibility**: `torch.compile` không hoạt động với custom Triton kernels trong `squeezedattention/kernels.py` hay `cuml` K-Means. Chỉ áp dụng cho HuggingFace model forward path.

> [!IMPORTANT]
> **vLLM serving**: vLLM là framework serving riêng, không tích hợp trực tiếp với SqueezedAttention Triton kernels. Script chỉ để benchmark so sánh KV cache management của vLLM.

---

## Open Questions

1. **GPU VRAM budget**: Server `/home/mtahackathon/` có bao nhiêu GB VRAM? LLaMA-2-7B-32K (FP16) cần ~16GB, AWQ experiment cần thêm ~5GB.

2. **vLLM version**: Nên dùng vLLM 0.4.x hay 0.5.x+? Flag `--gpu-memory-utilization` có trong cả hai nhưng module path khác nhau.

3. **Sliding window size**: Cho SinkCache / sliding window truncation, window size bao nhiêu? Đề xuất mặc định: 1024 tokens.

---

## Proposed Changes

### Component 1: KV Cache Size Calculator & torch.compile

#### [NEW] [kv_cache_calculator.py](file:///c:/Users/DangDuc/Downloads/SqueezedAttention-main (3)/SqueezedAttention-main/SqueezedAttention-main/kv_cache_calculator.py)

Standalone utility to compute KV cache size per token and total cache size for any model config.

```python
# Core formula:
# KV_bytes_per_token = 2 * num_layers * (num_kv_heads * head_dim) * precision_bytes
```

Features:
- Auto-detect params from HuggingFace model config (via `AutoConfig.from_pretrained`)
- Support for GQA models (uses `num_key_value_heads` when available, not `num_attention_heads`)
- Print table of cache sizes at various sequence lengths (1K, 4K, 8K, 16K, 32K)
- Compare FP16 vs FP32 vs INT8 cache precision
- CLI: `python kv_cache_calculator.py --model meta-llama/Llama-2-7b-hf --seq_lengths 1024 4096 16384`

---

#### [MODIFY] [benchmark_latency.py](file:///c:/Users/DangDuc/Downloads/SqueezedAttention-main (3)/SqueezedAttention-main/SqueezedAttention-main/benchmark_latency.py)

Add `torch.compile(model)` option with a `--compile` CLI flag:
- After `model.eval()`, add `model = torch.compile(model, mode="reduce-overhead")` when flag is set
- Add an additional benchmark config: `"Baseline+Compile"` measuring speedup from compilation alone
- Print KV cache size estimate before benchmarking using the formula

---

#### [MODIFY] [benchmark_memory.py](file:///c:/Users/DangDuc/Downloads/SqueezedAttention-main (3)/SqueezedAttention-main/SqueezedAttention-main/benchmark_memory.py)

- Add KV cache theoretical size printout (using the formula) alongside measured VRAM
- Allow `--compile` flag consistent with latency benchmark

---

### Component 2: Multi-Technique Inference Improvements

#### [NEW] [inference_optimizations.py](file:///c:/Users/DangDuc/Downloads/SqueezedAttention-main (3)/SqueezedAttention-main/SqueezedAttention-main/inference_optimizations.py)

A comprehensive demo/benchmark script that showcases each optimization technique:

| Technique | What it does | Implementation |
|-----------|-------------|----------------|
| **SDPA** | Use PyTorch's `scaled_dot_product_attention` | `attn_implementation="sdpa"` in `from_pretrained` |
| **Flash Attention** | FlashAttention-2 fused kernel | `attn_implementation="flash_attention_2"` |
| **Sliding Window** | Truncate KV cache to last N tokens | `SinkCache(window_length=1024, num_sink_tokens=4)` |
| **GQA** | Grouped-Query Attention (model-native) | Report GQA ratio and KV head count |
| **`torch.compile`** | Graph compilation | `torch.compile(model, mode="reduce-overhead")` |
| **Gradient checkpointing** | Trade compute for memory | `model.gradient_checkpointing_enable()` |

Each technique is benchmarked for:
- Prefill latency
- Generation latency (per token)
- Peak VRAM usage
- Output quality (first 50 generated tokens compared)

---

#### [NEW] [serve_vllm.py](file:///c:/Users/DangDuc/Downloads/SqueezedAttention-main (3)/SqueezedAttention-main/SqueezedAttention-main/serve_vllm.py)

Launcher script for vLLM OpenAI-compatible serving:

```bash
python serve_vllm.py --model meta-llama/Llama-2-7b-chat-hf --gpu-memory-utilization 0.85
```

Wraps `python -m vllm.entrypoints.openai.api_server` with pre-configured options, health check, and sample curl commands.

---

### Component 3: Activation-Aware AWQ Experiment

#### [NEW] [experiment_awq_unquantized_cache.py](file:///c:/Users/DangDuc/Downloads/SqueezedAttention-main (3)/SqueezedAttention-main/SqueezedAttention-main/experiment_awq_unquantized_cache.py)

End-to-end experiment script:

```python
model_id = "TheBloke/Meta-Llama-3-8B-Instruct-AWQ"
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,       # High-precision attention math
    device_map={"": 0},              # Single GPU pinning
    attn_implementation="sdpa"       # Tiled SDPA attention
)
```

**Strategy**: AWQ 4-bit quantized weights + FP16 unquantized KV cache + SDPA attention.

Experiment measures:
1. **Model load time** and **VRAM usage** (weights + cache separated)
2. **KV cache size** using formula (FP16 precision despite 4-bit weights)
3. **Generation quality** on sample prompts (perplexity proxy, generated text)
4. **Latency comparison**:
   - AWQ + SDPA (our config)
   - AWQ + eager attention
   - Full FP16 (if VRAM allows) as reference
5. **Memory savings**: Compare 4-bit weights + FP16 cache vs full FP16 model + FP16 cache

Output: JSON results + printed summary table.

---

#### [MODIFY] [model2path.json](file:///c:/Users/DangDuc/Downloads/SqueezedAttention-main (3)/SqueezedAttention-main/SqueezedAttention-main/LongBench/config/model2path.json)

Add AWQ model entry:
```json
"Llama-3-8B-AWQ": "TheBloke/Meta-Llama-3-8B-Instruct-AWQ"
```

---

## File Summary

| File | Action | Purpose |
|------|--------|---------|
| `kv_cache_calculator.py` | NEW | Formula-based KV cache size calculator CLI |
| `inference_optimizations.py` | NEW | Multi-technique optimization benchmark |
| `serve_vllm.py` | NEW | vLLM serving launcher |
| `experiment_awq_unquantized_cache.py` | NEW | AWQ + unquantized cache experiment |
| `benchmark_latency.py` | MODIFY | Add `--compile` flag + KV size printout |
| `benchmark_memory.py` | MODIFY | Add KV theoretical size + `--compile` flag |
| `model2path.json` | MODIFY | Add AWQ model entry |

---

## Verification Plan

### Automated Tests

```bash
# 1. KV cache calculator — dùng LLaMA-2-7B-32K local
python kv_cache_calculator.py --model /home/mtahackathon/models/LLaMA-2-7B-32K

# 2. Inference optimizations — dùng LLaMA-2-7B-32K
python inference_optimizations.py --model /home/mtahackathon/models/LLaMA-2-7B-32K --techniques sdpa compile gradient_checkpointing

# 3. AWQ experiment (cần cài autoawq)
python experiment_awq_unquantized_cache.py --num_samples 3 --max_new_tokens 50
```

### Manual Verification

- Verify KV cache formula cho LLaMA-2-7B-32K (32 layers × 32 heads × 128 dim × 2 bytes = 524,288 bytes/token ≈ 0.5 MB/token)
- Verify `torch.compile` không crash với LLaMA-2-7B-32K
- Verify AWQ model load + generate text hợp lý
- So sánh latency giữa các kỹ thuật optimization
- Đảm bảo các script mới tương thích với pipeline hiện tại (pred.py, benchmark_latency.py, benchmark_memory.py)
