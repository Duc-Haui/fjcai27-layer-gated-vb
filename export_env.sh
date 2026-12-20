#!/bin/bash
# ==============================================================================
# SCRIPT XUẤT MÔI TRƯỜNG CONDA HIỆN TẠI
# Chạy script này trên máy Ubuntu gốc (máy mtahackathon)
# ==============================================================================

ENV_NAME="sq310"

echo "========================================="
echo "  XUẤT MÔI TRƯỜNG CONDA: ${ENV_NAME}"
echo "========================================="

# 1. Xuất file conda environment (đầy đủ tất cả packages)
echo "📦 Đang xuất conda environment..."
conda env export -n ${ENV_NAME} > environment_full.yml
echo "✅ Đã tạo: environment_full.yml"

# 2. Xuất danh sách pip packages riêng (dự phòng)
echo "📦 Đang xuất pip freeze..."
conda run -n ${ENV_NAME} pip freeze > requirements_freeze.txt
echo "✅ Đã tạo: requirements_freeze.txt"

# 3. Xuất conda-pack (đóng gói toàn bộ env thành 1 file .tar.gz)
#    Cách này nhanh nhất khi import vào máy khác cùng OS
echo ""
echo "📦 Đang cài conda-pack (nếu chưa có)..."
conda install -y -c conda-forge conda-pack 2>/dev/null || pip install conda-pack

echo "📦 Đang đóng gói môi trường (có thể mất 5-10 phút)..."
conda pack -n ${ENV_NAME} -o sq310_packed.tar.gz --ignore-editable-packages
echo "✅ Đã tạo: sq310_packed.tar.gz"

echo ""
echo "========================================="
echo "  HOÀN THÀNH! Bạn có 3 file:"
echo "  1. environment_full.yml    (conda env create)"
echo "  2. requirements_freeze.txt (pip install -r)"  
echo "  3. sq310_packed.tar.gz     (giải nén trực tiếp)"
echo "========================================="
echo ""
echo "💡 Để import trên máy khác (CÁCH NHANH NHẤT):"
echo "   mkdir -p ~/anaconda3/envs/sq310"
echo "   tar -xzf sq310_packed.tar.gz -C ~/anaconda3/envs/sq310"
echo "   conda activate sq310"
echo "   conda-unpack"
