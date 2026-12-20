#!/bin/bash

# ==============================================================================
# INTEGRATED PIPELINE: SQUEEZED ATTENTION + BENCHMARKS
# ==============================================================================

REPO="/media/an/720CDC460CDC074F/DucDang/SqueezedAttention/SqueezedAttention-main"
VA_PROJECT="/media/an/720CDC460CDC074F/DucDang/SqueezedAttention/value_aware_squeezed_project"
export CUSTOM_TRANSFORMERS="${REPO}/transformers/src"
export PYTHONPATH="${VA_PROJECT}:${REPO}:$PYTHONPATH"
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHON="python"

PATH_TO_CLUSTERS="${REPO}/Clusters-GPU/" 
PRED_DIR_NAME="pred" 
export PRED_DIR="$PRED_DIR_NAME"

PERC_CLUSTERS=5
PERCENTILES=("0.70" "0.80" "0.90")
MODEL_NAME="LLaMA-2-7B-32K" 
MODEL_PATH="/media/an/720CDC460CDC074F/DucDang/SqueezedAttention/models/LLaMA-2-7B-32K"
AWQ_MODEL_PATH="/media/an/720CDC460CDC074F/DucDang/SqueezedAttention/models/LLaMA-2-7B-32K-AWQ"
DATASETS=("multifieldqa_en" "narrativeqa")

cd $REPO

# ─── PHẦN 1: BÁO CÁO PHÂN TÍCH HIỆU NĂNG & BỘ NHỚ (SIDE EXPERIMENTS) ─────────
echo "========================================================="
echo ">>> PHẦN 1: BENCHMARK HIỆU NĂNG & VRAM (SIDE EXPERIMENTS)"
echo "========================================================="

echo "1. Tính toán lý thuyết KV Cache:"
$PYTHON kv_cache_calculator.py --model $MODEL_PATH --seq_lengths 1024 4096 8192

echo ""
echo "2. Tối ưu suy luận (SDPA & Gradient Checkpointing):"
$PYTHON inference_optimizations.py --model $MODEL_PATH --techniques sdpa gradient_checkpointing

echo ""
echo "3. Thực nghiệm W4A16 độc lập (AWQ + KV FP16):"
$PYTHON experiment_awq_unquantized_cache.py --model $MODEL_PATH --use_bnb_4bit --num_samples 3 --max_new_tokens 50


# ─── PHẦN 2: CHẠY PIPELINE CHÍNH (CLUSTERING & PRED) ─────────────────────────
echo ""
echo "========================================================="
echo ">>> PHẦN 2: PIPELINE CHÍNH (SQUEEZED ATTENTION ACCURACY)"
echo "========================================================="

cd $REPO
for DATASET in "${DATASETS[@]}"; do
    CLUSTERS_DIR="${PATH_TO_CLUSTERS}${DATASET}/"
    mkdir -p "$CLUSTERS_DIR"
    
    if [ "$(ls -A $CLUSTERS_DIR)" ]; then
        echo "✅ [SKIP] Đã tìm thấy file cụm cho ${DATASET}, bỏ qua Bước Clustering."
    else
        echo "🔄 [RUN] Không tìm thấy cụm, bắt đầu Clustering cho: ${DATASET}..."
        PYTHONPATH="${CUSTOM_TRANSFORMERS}:$PYTHONPATH" $PYTHON offline_clustering.py $MODEL_NAME \
            --dataset $DATASET \
            --percent_clusters $PERC_CLUSTERS \
            --observation_window 100 \
            --output_path "$CLUSTERS_DIR" \
            --load_awq \
            --awq_model_path "$AWQ_MODEL_PATH"
        
        if [ $? -ne 0 ]; then
            echo "❌ [ERROR] Clustering thất bại!"
            exit 1
        fi
    fi
done

cd ${REPO}/LongBench

# ─── BƯỚC 2 & 3: CHẠY PRED & EVAL ─────────────────────────────────────────────
for DATASET in "${DATASETS[@]}"; do
    echo "========================================================="
    echo ">>> BƯỚC 2 & 3: Xử lý dataset: ${DATASET}"
    echo "========================================================="

    echo "🚀 Chạy Baseline (AWQ)..."
    $PYTHON pred.py --model $MODEL_NAME --task $DATASET --load_awq --awq_model_path $AWQ_MODEL_PATH
    $PYTHON eval.py --model $MODEL_NAME 

    for PERCENTILE in "${PERCENTILES[@]}"; do
        echo "🚀 Chạy Squeezed Attention (Pruning: ${PERCENTILE})..."
        PYTHONPATH="${CUSTOM_TRANSFORMERS}:$PYTHONPATH" $PYTHON pred.py \
            --model $MODEL_NAME \
            --use_centroids \
            --percentile $PERCENTILE \
            --percent_clusters $PERC_CLUSTERS \
            --path_to_clusters $PATH_TO_CLUSTERS \
            --obs_window 100 \
            --task $DATASET \
            --load_awq \
            --awq_model_path $AWQ_MODEL_PATH

        PYTHONPATH="${CUSTOM_TRANSFORMERS}:$PYTHONPATH" $PYTHON eval.py \
            --model $MODEL_NAME \
            --use_centroids \
            --percentile $PERCENTILE \
            --percent_clusters $PERC_CLUSTERS
    done
done

# ─── BƯỚC 4: BẢNG KẾT QUẢ TỔNG HỢP ───────────────────────────────────────────
echo "========================================================="
echo ">>> BẢNG KẾT QUẢ CUỐI CÙNG"
echo "========================================================="

$PYTHON << 'PYEOF'
import os
os.environ["PERC_CLUSTERS"] = str('${PERC_CLUSTERS}')
import json, os
model = "LLaMA-2-7B-32K"
datasets = ["multifieldqa_en", "narrativeqa"]
percentiles = [0.70, 0.80, 0.90]
perc_clusters = int(os.environ.get("PERC_CLUSTERS", 5))
pred_dir = os.environ.get("PRED_DIR", "pred")

print(f"{'Config':<15} {'Budget':<8} " + " ".join([f"{d[:4].upper():<10}" for d in datasets]))
print("="*60)

def get_score(d_name, conf_dir):
    p = f"{pred_dir}/{conf_dir}/result.json" 
    if os.path.exists(p):
        with open(p) as f: return json.load(f).get(d_name, "N/A")
    return "N/A"

base_scores = [get_score(d, f"{model}_baseline") for d in datasets]
print(f"{'All KV':<15} {'1.000':<8} " + " ".join([f"{s:<10}" for s in base_scores]))

for p in percentiles:
    conf = f"{model}_PC{perc_clusters}_PERC{p}"
    sq_scores = [get_score(d, conf) for d in datasets]
    budget = (perc_clusters / 100.0) + (1.0 - p)
    print(f"{'Sq-'+str(int(p*100))+'%':<15} {budget:<8.3f} " + " ".join([f"{s:<10}" for s in sq_scores]))
print("="*60)
PYEOF
