# Layer-Gated Value-Variance Boosting

Code and results for the FJCAI 2027 paper **"Layer-Gated Value-Variance Boosting: Bringing Cluster-Based KV Cache Retrieval Closer to Full Attention"** (Hong Duc Dang, Trung Tin Nguyen, Ly Vu; Institute of ICT, Le Quy Don Technical University).

**Idea.** Squeezed Attention (SQ) scores each key cluster through its centroid. Value-variance boosting (VB) multiplies the cluster score by `1 + γ·σ̃`, where σ̃ is the per-head min–max normalized Value variance of the cluster. The boost is applied in layers 0 and 1 only (the gate). Clustering, the threshold rule and the model are those of the original SQ code (β = 0). The compressed model's output moves closer to Full KV, and LongBench F1 does not drop.

## Main results (test)

LLaMA-2-7B-32K (AWQ 4-bit); Qasper, NarrativeQA, MultiFieldQA-en; compression 70/80/90%; 3 clustering seeds. γ is chosen on validation data with the 1-SE rule, and only the chosen γ is run on test.

| | SQ (threshold) | ClusterKV (budget) |
|---|---|---|
| Selected γ | 2 | 4 |
| Closeness to Full KV (token F1 vs. Full KV answer, ×100) | +1.00 [+0.48, +1.54] | +4.74 [+3.89, +5.61] |
| ΔF1 LongBench | +0.10 [−0.15, +0.36] | +0.20 [−0.30, +0.70] |
| Off-topic answers (without / with VB, McNemar) | 62 / 40, p = 0.037 | 222 / 164, p = 0.004 |

Brackets are 95% paired-bootstrap intervals. Full tables are in `value_aware_squeezed_project/scripts/ket_qua_vb*/`.

## Layout

```
SqueezedAttention-main/            original Squeezed Attention repo, lightly patched
  run_offline_clustering.sh        SQ baseline (γ = 0) and Full KV
  transformers/                    patched HF fork; src/.../llama/modeling_llama.py selects clusters at inference
  LongBench/                       pred.py, eval.py, pred_* (predictions used in the paper)
value_aware_squeezed_project/
  patches/offline_clustering_value_aware.py   clustering + σ̃ + layer gate + -bn normalisation + threshold T
  value_aware/                     clustering.py, threshold.py, retrieval.py
  scripts/
    run_repeat_vb.sh               MAIN SCRIPT: seeds × γ, checks, cluster cleanup, aggregation
    run_joint_kvcluster.sh         one (seed, γ) configuration, called by run_repeat_vb.sh
    tao_tap_valid.py, tach_mfqa.py            build validation sets (Qasper, NarrativeQA; MFQA 50 val / 100 test)
    kiem_tra_gamma_layer.py        F1 tables, 1-SE choice of γ, closeness to Full KV
    dem_cau_loi.py, xem_mau_cau.py error categories + McNemar, sample answers
    xuat_ket_qua.py                F1 function shared by the scripts above
    chay_P0_kept.sh                token share read per layer under the threshold rule
    lay_tensor_vong2.py, vong2_phan_tich.py   mechanism analysis (layer-wise attention error) -> ket_qua_vong2.txt
    ve_hinh_vong2.py, ve_hinh_longbench.py, xu_huong_gamma.py   figures
    ket_qua_*/                     result tables and figures
```

## Setup

1. `conda env create -f environment.yml`, then activate it.
2. Install the patched transformers in editable mode and check where it resolves:
   ```
   pip install -e SqueezedAttention-main/transformers --no-deps --no-build-isolation
   python -c "import transformers, os; print(os.path.realpath(transformers.__file__))"
   ```
   The printed path must lie inside `SqueezedAttention-main/transformers`.
3. Put the AWQ model at `$HOME/models/LLaMA-2-7B-32K-AWQ`, or set `AWQ_MODEL_PATH`. `SqueezedAttention-main/awq_quantization_colab.py` quantizes it with a fixed seed.
4. Validation data (run in `value_aware_squeezed_project/scripts/`):
   ```
   python3 tao_tap_valid.py --kiem_tra && python3 tao_tap_valid.py
   python3 tach_mfqa.py
   ```

## Mechanism analysis (optional, GPU)

In `value_aware_squeezed_project/scripts/`:
```
python3 lay_tensor_vong2.py LLaMA-2-7B-32K --dataset qasper_val --limit 20 --seed 0 \
    --keep 0.3 0.1 --load_awq --awq_model_path $HOME/models/LLaMA-2-7B-32K-AWQ --out ket_qua_vong2.jsonl
python3 vong2_phan_tich.py tong_hop ket_qua_vong2.jsonl      # summary, same format as ket_qua_vong2.txt
python3 ve_hinh_vong2.py ket_qua_vong2.jsonl --out ket_qua_gamma/figs/ --lang en
```
The raw `ket_qua_vong2.jsonl` (about 60 MB) is not in the repo; `ket_qua_vong2.txt` holds the summary used in the paper.

## Reproduce

All commands run in `value_aware_squeezed_project/scripts/`.

**A. Recompute the tables from the included predictions (no GPU, a few minutes)**
```
GAMMAS=2 bash run_repeat_vb.sh --tong_hop                                        # SQ        -> ket_qua_vb/
SQ_SELECT_MODE=budget SQ_BOOST_NORM=0 GAMMAS=4 bash run_repeat_vb.sh --tong_hop  # ClusterKV -> ket_qua_vb_budget/
```
The 13 prediction folders in `SqueezedAttention-main/LongBench/` (about 19 MB) are enough for this: `pred_baseline`, `pred_s{0,1,2}_{thr,bgt}`, `pred_E1_b0_g2_s{0,1,2}-bn_thr_gl0-1`, `pred_E1_b0_g4_s{0,1,2}_bgt_gl0-1`. The γ sweep on validation data is not included; rerun it with option B.

**B. Rerun everything (GPU; about 4 h per seed × γ, use `tmux`)**
```
GAMMAS="2 4 8" DATASETS="qasper_val narrativeqa_val multifieldqa_en" bash run_repeat_vb.sh --kiem_tra   # dry check
# γ sweep on validation
GAMMAS="2 4 8" DATASETS="qasper_val narrativeqa_val multifieldqa_en" bash run_repeat_vb.sh
SQ_SELECT_MODE=budget SQ_BOOST_NORM=0 GAMMAS="2 4 8" DATASETS="qasper_val narrativeqa_val multifieldqa_en" bash run_repeat_vb.sh
# test with the selected γ
GAMMAS=2 DATASETS="qasper narrativeqa multifieldqa_en" bash run_repeat_vb.sh
SQ_SELECT_MODE=budget SQ_BOOST_NORM=0 GAMMAS=4 DATASETS="qasper narrativeqa multifieldqa_en" bash run_repeat_vb.sh
```
Quote lists: `GAMMAS="2 4 8"`. `GAMMAS=2 4 8` fails with `4: command not found`.

| Variable | Default | Meaning |
|---|---|---|
| `SEEDS` | `0 1 2` | clustering seeds |
| `PCTS` | `0.7 0.8 0.9` | compression levels |
| `GAMMAS` | `4` | boost strengths |
| `GAMMA_LAYERS` | `0,1` | boosted layers |
| `SQ_SELECT_MODE` | `threshold` | `threshold` = SQ, `budget` = ClusterKV |
| `SQ_BOOST_NORM` | `1` | per-head normalisation of the boost factor (SQ); set `0` for ClusterKV |
| `FULL_KV` | `pred_baseline` | Full KV predictions used for closeness |
| `XOA_CUM` / `MIN_GB` | `1` / `40` | delete cluster folders when done; stop below `MIN_GB` GB free |

Prediction folders: `pred_E1_b0_g<γ>_s<seed>[-bn]_{thr|bgt}_gl0-1` (with boost), `pred_s<seed>_{thr|bgt}` (SQ, γ = 0), `pred_baseline` (Full KV).

## Where the method lives

1. **Layer gate.** `BOOST_LAYERS = (0, 1)` in `patches/offline_clustering_value_aware.py` sets σ̃ = 0 in all other layers at clustering time, so the threshold T is calibrated on the gated scores.
2. **`-bn` normalisation** (`SQ_BOOST_NORM=1`, SQ only). Inside each head, `1 + γσ̃` is divided by its size-weighted mean and stored back as `σ' = ((1+γσ̃)/TB − 1)/γ`. Under the budget rule it does not change rankings, so ClusterKV uses `SQ_BOOST_NORM=0`.
3. **Threshold T.** `value_aware/threshold.py` takes one quantile shared by all layers and heads, as `run_global_threshold` in the original repo, on boosted scores.

## Acknowledgements

Built on [Squeezed Attention](https://arxiv.org/abs/2411.09688) (Hooper et al., ACL 2025) and its public code. Original files in `SqueezedAttention-main/` keep their license.
