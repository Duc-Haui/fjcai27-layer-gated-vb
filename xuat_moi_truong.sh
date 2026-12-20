#!/usr/bin/env bash
# =============================================================================
#  xuat_moi_truong.sh — chay tren MAY CU, xuat moi truong de dung o may khac.
#
#      conda activate sq310
#      bash xuat_moi_truong.sh
#
#  Sinh ra thu muc  moi_truong/  gom:
#      environment.yml          conda --from-history  (KHA CHUYEN, dung cai nay)
#      environment_day_du.yml   conda export day du   (chi de tra cuu/ghim lai)
#      requirements-pip.txt     pip freeze DA LOC     (bo editable + RAPIDS)
#      da_loai_bo.txt           nhung dong bi loc, kem ly do
#      thong_tin_may.txt        python/torch/CUDA/GPU cua may cu
#      SETUP.md                 cac buoc cai o may moi
# =============================================================================
set -e
set -o pipefail

OUT="${1:-moi_truong}"
mkdir -p "$OUT"

command -v conda >/dev/null || { echo "!! Khong thay conda."; exit 1; }
if [ -z "${CONDA_DEFAULT_ENV:-}" ] || [ "$CONDA_DEFAULT_ENV" = "base" ]; then
    echo "!! Chua activate env. Chay:  conda activate sq310"
    exit 1
fi
ENV_NAME="$CONDA_DEFAULT_ENV"
echo "=== Moi truong dang kich hoat: $ENV_NAME"

# ─── 1. conda ───────────────────────────────────────────────────────────────
# --from-history chi ghi nhung goi BAN DA YEU CAU, khong ghi build string
# (vd =py310h7f8727e_0). Build string gan chat vao kien truc + phien ban thu
# vien he thong cua may cu, sang may khac thuong khong giai duoc.
conda env export --from-history > "$OUT/environment.yml"
conda env export                > "$OUT/environment_day_du.yml"
echo "=== conda: da xuat 2 file"

# ─── 2. pip, co loc ─────────────────────────────────────────────────────────
# Bo ba nhom:
#   (a) editable / duong dan noi bo  -> may khac khong co duong dan do.
#       transformers va repo nay deu cai bang `pip install -e .`, phai cai lai
#       TU MA NGUON o may moi, khong phai tu pip.
#   (b) RAPIDS / dask-cuda / cupy  -> clustering.py da chuyen sang import
#       tuy chon va khong dung toi; giu lai ton ~5 GB wheel va rat de vo
#       phien ban voi CUDA cua may moi.
#   (c) cac goi nvidia-*-cu12  -> pip tu keo ve theo torch, khong ghim tay.
pip freeze > "$OUT/.pip_raw.txt"

LOC_EDIT='(^-e |^-f |@ file://|^#)'
LOC_RAPIDS='^(cudf|cuml|cugraph|cuspatial|cuproj|cuxfilter|dask-cuda|dask-cudf|dask-expr|dask|distributed|raft-dask|pylibraft|pylibcugraph|rmm|ucx-py|cupy|nvtx|treelite)([-_=]|$)'
LOC_NVIDIA='^nvidia-[a-z0-9-]+-cu[0-9]+=='
# (d) torch & ban than ho -> SETUP buoc 2 cai rieng tu index CUDA dung.
#     De lai trong requirements thi pip co the thay the bang ban khac CUDA.
LOC_TORCH='^(torch|torchvision|torchaudio|triton)=='

awk -v e="$LOC_EDIT" -v r="$LOC_RAPIDS" -v n="$LOC_NVIDIA" -v t="$LOC_TORCH" '
{
  if ($0 ~ e) { print $0 "    # BO: cai editable / duong dan noi bo" > "/dev/stderr"; next }
  if ($0 ~ r) { print $0 "    # BO: RAPIDS/dask — code khong dung"   > "/dev/stderr"; next }
  if ($0 ~ n) { print $0 "    # BO: pip tu keo theo torch"           > "/dev/stderr"; next }
  if ($0 ~ t) { print $0 "    # BO: cai rieng o SETUP buoc 2"        > "/dev/stderr"; next }
  print
}' "$OUT/.pip_raw.txt" > "$OUT/requirements-pip.txt" 2> "$OUT/da_loai_bo.txt"

rm -f "$OUT/.pip_raw.txt"
echo "=== pip: giu $(wc -l < "$OUT/requirements-pip.txt") goi, loai $(wc -l < "$OUT/da_loai_bo.txt") goi"

# ─── 3. Thong tin may cu ────────────────────────────────────────────────────
{
  echo "# Moi truong may CU — de doi chieu khi cai o may moi"
  echo "ngay xuat    : $(date '+%F %R %Z')"
  echo "env          : $ENV_NAME"
  echo "python       : $(python -V 2>&1)"
  echo ""
  python - <<'PY' 2>/dev/null || echo "torch       : KHONG IMPORT DUOC"
import torch
print(f"torch        : {torch.__version__}")
print(f"CUDA cua torch: {torch.version.cuda}")
print(f"cuDNN        : {torch.backends.cudnn.version()}")
print(f"CUDA kha dung: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        cc = torch.cuda.get_device_capability(i)
        print(f"GPU {i}        : {torch.cuda.get_device_name(i)}  "
              f"sm_{cc[0]}{cc[1]}  "
              f"{torch.cuda.get_device_properties(i).total_memory/2**30:.1f} GB")
print(f"kien truc torch ho tro: {' '.join(torch.cuda.get_arch_list())}")
PY
  echo ""
  echo "driver NVIDIA:"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null \
    | sed 's/^/  /' || echo "  (khong co nvidia-smi)"
  echo ""
  echo "nvcc         : $(nvcc --version 2>/dev/null | tail -1 || echo 'khong co')"
  echo ""
  echo "goi then chot:"
  pip list 2>/dev/null | grep -iE '^(torch|transformers|autoawq|accelerate|datasets|numpy|triton|tokenizers|safetensors) ' \
    | sed 's/^/  /'
} > "$OUT/thong_tin_may.txt"
echo "=== Da ghi thong_tin_may.txt"

# ─── 4. Huong dan cai o may moi ─────────────────────────────────────────────
TORCH_V=$(python -c "import torch;print(torch.__version__)" 2>/dev/null || echo "2.2.2+cu121")
CU=$(python -c "import torch;print((torch.version.cuda or '12.1').replace('.',''))" 2>/dev/null || echo "121")

cat > "$OUT/SETUP.md" <<EOF
# Cai moi truong o may moi

Xuat tu \`$ENV_NAME\` ngay $(date '+%F').
Doi chieu \`thong_tin_may.txt\` voi may moi TRUOC khi bat dau.

## 0. Kiem tra GPU cua may moi

\`\`\`bash
nvidia-smi
\`\`\`

Driver phai du moi cho CUDA $(python -c "import torch;print(torch.version.cuda)" 2>/dev/null || echo 12.1)
(CUDA 12.1 can driver >= 530, hoac >= 525 neu co forward-compat).
Neu GPU khac doi kien truc, xem dong "kien truc torch ho tro" trong
\`thong_tin_may.txt\` — phai co sm cua GPU moi trong danh sach do.

## 1. Tao env

\`\`\`bash
conda env create -n $ENV_NAME -f environment.yml
conda activate $ENV_NAME
\`\`\`

Neu bao khong giai duoc goi: dung \`environment_day_du.yml\` de tra cuu phien
ban chinh xac, nhung dung \`create\` thang tu no — build string trong do gan
chat vao may cu.

## 2. Cai torch TRUOC, dung ban khop CUDA cua may moi

Buoc nay phai di truoc buoc 3, neu khong pip se keo ve ban torch mac dinh
(CPU hoac CUDA khac) roi cac goi sau bam vao ban sai do.

\`\`\`bash
pip install torch==$TORCH_V --index-url https://download.pytorch.org/whl/cu$CU
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
\`\`\`

## 3. Cac goi pip con lai

\`\`\`bash
pip install -r requirements-pip.txt

# torch KHONG duoc doi sau buoc nay:
python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
\`\`\`

Neu dong tren in ra phien ban khac buoc 2 thi mot goi nao do da keo torch
khac ve — cai lai torch theo buoc 2 roi \`pip install --no-deps\` goi do.

\`autoawq\` ghim chat theo phien ban torch. Doi torch thi phai cai lai
autoawq cho khop, neu khong se loi khi nap mo hinh AWQ.

## 4. Hai goi cai TU MA NGUON (khong co trong requirements)

\`\`\`bash
cd SqueezedAttention-main/transformers && pip install -e . && cd ../..
cd SqueezedAttention-main && pip install -e . && cd ..
\`\`\`

\`transformers\` o day la ban da va cua luan van — **khong duoc** cai
\`transformers\` tu PyPI de de len.

## 5. Sua duong dan tuyet doi trong script

Cac file sau ghim cung duong dan cua may cu, phai sua:

| File | Bien |
|---|---|
| \`SqueezedAttention-main/run_offline_clustering.sh\` | \`REPO\`, \`VA_PROJECT\`, \`AWQ_MODEL_PATH\`, \`LD_LIBRARY_PATH\` |
| \`value_aware_squeezed_project/scripts/run_E1.sh\` | \`REPO\`, \`VA_PROJECT\`, \`AWQ_MODEL_PATH\` |
| \`value_aware_squeezed_project/scripts/run_repeat.sh\` | \`REPO\`, \`VA_PROJECT\` |

Rieng \`LD_LIBRARY_PATH\` trong \`run_offline_clustering.sh\` dang tro vao
\`/home/an/miniconda3/envs/sq310/lib\` — duong dan cua MOT NGUOI KHAC, khong
ton tai. Thay bang \`\$CONDA_PREFIX/lib\`:

\`\`\`bash
sed -i 's#/home/an/miniconda3/envs/sq310/lib#\$CONDA_PREFIX/lib#' \\
  SqueezedAttention-main/run_offline_clustering.sh
\`\`\`

## 6. Mo hinh va du lieu (khong nam trong repo)

- **Mo hinh AWQ**: tai \`LLaMA-2-7B-32K-AWQ\` ve, roi tro \`AWQ_MODEL_PATH\`
  vao thu muc do.
- **LongBench**: \`datasets\` tu tai tu HuggingFace o lan chay dau, can mang.

## 7. Kiem tra nhanh (2 mau, vai phut)

\`\`\`bash
SQ_LIMIT=2 SQ_SELECT_MODE=budget ONLY=sq SEEDS="0" FULL_PCTS="0.9" \\
  DATASETS="qasper" bash value_aware_squeezed_project/scripts/run_repeat.sh
\`\`\`

Trong log phai thay dong:

\`\`\`
[SQDBG] ... mode=budget target=0.100 kept=0.09xx ratio=1.00x ... nmin=0
\`\`\`

\`ratio\` khong xap xi 1.00 nghia la ban \`modeling_llama.py\` chua duoc va —
chay \`python3 value_aware_squeezed_project/scripts/va_clusterkv.py --base .\`

Don sach sau khi thu:

\`\`\`bash
rm -rf SqueezedAttention-main/Clusters-GPU-s0-lim2 \\
       SqueezedAttention-main/LongBench/pred_*-lim2*
\`\`\`
EOF

echo "=== Da ghi SETUP.md"
echo ""
echo "================================================================"
echo "  XONG. Thu muc: $(cd "$OUT" && pwd)"
echo "================================================================"
ls -la "$OUT" | tail -n +2 | awk '{printf "  %8s  %s\n", $5, $9}'
echo ""
echo "Doc $OUT/da_loai_bo.txt de chac nhung goi bi loai deu khong can."
echo "Dua ca thu muc $OUT/ vao git roi push — no nho va la thu may moi can."
