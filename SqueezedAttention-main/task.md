# Task Checklist

## Component 1: KV Cache Calculator + torch.compile
- [ ] Create `kv_cache_calculator.py`
- [ ] Modify `benchmark_latency.py` — add `--compile` flag + KV size printout
- [ ] Modify `benchmark_memory.py` — add KV theoretical size + `--compile` flag

## Component 2: Multi-Technique Inference Optimizations
- [ ] Create `inference_optimizations.py`
- [ ] Create `serve_vllm.py`

## Component 3: AWQ Experiment
- [ ] Create `experiment_awq_unquantized_cache.py`
- [ ] Update `model2path.json` with AWQ entry

## Verification
- [ ] Review all scripts for correctness
