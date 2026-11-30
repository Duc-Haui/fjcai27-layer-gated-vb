# Boosting_FJCAI_2027

Mã nguồn và kết quả cho bài FJCAI 2027 **"Layer-Gated Value-Variance Boosting: Bringing Cluster-Based KV Cache Retrieval Closer to Full Attention"** (Đặng Hồng Đức, Nguyễn Trung Tín, Vũ Ly – Viện CNTT, Đại học Kỹ thuật Lê Quý Đôn).

Bản tiếng Anh: [README.md](README.md)

**Ý tưởng.** Squeezed Attention (SQ) chấm điểm cụm Key qua tâm cụm. Value-variance boosting (VB) nhân điểm cụm với `1 + γ·σ̃` (σ̃ là phương sai Value chuẩn hoá của cụm). Boost ở mọi layer gần như không đổi độ chính xác, vì nó chỉ có lợi ở layer 0–1 và hơi có hại ở các layer sâu. Bài này **chỉ boost ở layer 0–1**. β = 0, phân cụm giữ nguyên như repo gốc của SQ.

## Kết quả chính

Thiết lập chung:
- Mô hình: LLaMA-2-7B-32K (AWQ 4 bit).
- Dữ liệu: Qasper, NarrativeQA, MultiFieldQA-en.
- Mức nén: 70 / 80 / 90%. Mỗi cấu hình chạy 3 seed phân cụm.
- γ chọn trên tập val bằng quy tắc 1-SE, sau đó chỉ báo cáo γ đã chọn trên test.

| Test | SQ (threshold) | ClusterKV (budget) |
|---|---|---|
| γ đã chọn | 2 | 4 |
| Độ gần Full KV (F1 so với câu trả lời Full KV) | +1.00 [+0.48, +1.54] | +4.74 [+3.89, +5.61] |
| ΔF1 LongBench | +0.10 [−0.15, +0.36] | +0.20 [−0.30, +0.70] |
| Câu lạc đề (McNemar) | 62/40, p = 0.037 | 222/164, p = 0.004 |
| Tỷ lệ token đọc | gần như không đổi (27.36→27.35% khi nén 70%) | cố định theo ngân sách |

Ngoặc vuông là khoảng tin cậy 95% (bootstrap theo cặp). Bảng đầy đủ nằm trong `value_aware_squeezed_project/scripts/ket_qua_vb*/`.

## Cấu trúc

```
Boosting_FJCAI_2027/
├── README.md, README_vi.md
├── don_dep.sh                         dọn file không liên quan (xem mục Dọn repo)
├── environment.yml, Dockerfile, ...   môi trường
├── SqueezedAttention-main/            repo gốc Squeezed Attention (đã vá)
│   ├── run_offline_clustering.sh      mốc SQ gốc (γ = 0) và Full KV
│   ├── transformers/.../llama/modeling_llama.py   chọn cụm lúc suy luận (+ SQ_GAMMA_LAYERS)
│   └── LongBench/                     pred.py, eval.py, data_val/, pred_*/ (không đưa lên git)
└── value_aware_squeezed_project/
    ├── patches/offline_clustering_value_aware.py  gom cụm + σ̃ + gate L0–1 + chuẩn hoá -bn + ngưỡng T
    ├── value_aware/                   clustering.py, threshold.py, retrieval.py
    └── scripts/
        ├── run_repeat_vb.sh           SCRIPT CHẠY CHÍNH (lặp seed × γ, kiểm tra, xoá cụm, tổng hợp)
        ├── run_vb_once.sh             chạy 1 cấu hình (tên cũ run_joint_kvcluster.sh)
        ├── tao_tap_valid.py           tạo tập val Qasper / NarrativeQA
        ├── tach_mfqa.py               chia MFQA: 50 val / 100 test
        ├── kiem_tra_gamma_layer.py    bảng F1, chọn γ (1-SE), so với Full KV
        ├── dem_cau_loi.py             loại lỗi + McNemar (có cột Full KV)
        ├── xem_mau_cau.py             câu trả lời mẫu
        ├── xu_huong_gamma.py          xu hướng theo γ
        ├── xuat_ket_qua.py            hàm F1 (các file trên import)
        ├── chay_P0_kept.sh            đếm token đọc dưới threshold -> logs_P0/
        ├── lay_tensor_vong2.py        đo cơ chế (đặt trong SqueezedAttention-main/ khi chạy)
        ├── vong2_phan_tich.py         phân tích cơ chế -> vong2.txt
        ├── ve_hinh_vong2.py           fig_gating, fig_layer_delta_e, fig_mechanism
        ├── ve_hinh_longbench.py       hình F1 LongBench
        ├── ket_qua_vb/                kết quả SQ (val.txt, test_g*.txt, dem_loi_*.txt)
        ├── ket_qua_vb_budget/         kết quả ClusterKV
        ├── ket_qua_gamma/             quét γ budget + hình
        └── logs_P0/                   log đếm token đọc
```

## Phụ thuộc giữa các file

```
run_repeat_vb.sh
 ├─ run_vb_once.sh  (1 seed × 1 γ)
 │   ├─ patches/offline_clustering_value_aware.py ── value_aware/{clustering,threshold}.py
 │   ├─ LongBench/pred.py ── transformers/.../modeling_llama.py
 │   ├─ LongBench/eval.py
 │   └─ run_offline_clustering.sh   (mốc SQ gốc / Full KV)
 ├─ run_offline_clustering.sh       (tự chạy mốc pred_s<seed>_thr|_bgt nếu thiếu)
 ├─ tach_mfqa.py
 └─ --tong_hop: kiem_tra_gamma_layer.py, dem_cau_loi.py, xem_mau_cau.py
                 (cả ba import xuat_ket_qua.py; dem_cau_loi, xem_mau_cau import kiem_tra_gamma_layer)
tao_tap_valid.py ── tach_mfqa.py
chay_P0_kept.sh ── run_vb_once.sh
lay_tensor_vong2.py ── vong2_phan_tich.py ── value_aware/clustering.py
ve_hinh_longbench.py, xu_huong_gamma.py ── kiem_tra_gamma_layer.py
```

Muốn kiểm tra lại sơ đồ này trên chính máy chạy: `bash don_dep.sh` (chế độ xem, không đổi file nào).

## Cài đặt

1. Tạo môi trường: `conda env create -f environment.yml`, rồi kích hoạt môi trường vừa tạo.
2. Cài transformers đã vá ở chế độ editable:
   ```
   pip install -e SqueezedAttention-main/transformers --no-deps --no-build-isolation
   python -c "import transformers, os; print(os.path.realpath(transformers.__file__))"
   ```
   Dòng in ra phải nằm trong `Boosting_FJCAI_2027/SqueezedAttention-main/transformers`.
3. Model AWQ đặt ở `$HOME/models/LLaMA-2-7B-32K-AWQ`. Nếu để chỗ khác, đặt biến `AWQ_MODEL_PATH=...`.
4. Dữ liệu val (chạy trong `value_aware_squeezed_project/scripts/`):
   ```
   python3 tao_tap_valid.py --kiem_tra && python3 tao_tap_valid.py
   python3 tach_mfqa.py            # MFQA: 50 val / 100 test, seed 2024
   ```

## Chạy lại thực nghiệm

### Cách A: tính lại bảng từ các pred có sẵn trong repo (không cần GPU, vài phút)
```
GAMMAS=2 bash run_repeat_vb.sh --tong_hop                                      # SQ        -> ket_qua_vb/
SQ_SELECT_MODE=budget SQ_BOOST_NORM=0 GAMMAS=4 bash run_repeat_vb.sh --tong_hop  # ClusterKV -> ket_qua_vb_budget/
```
Bảng chọn γ (`val.txt`) được giữ nguyên như đã tính. Pred quét γ trên val (SQ γ=4,8; ClusterKV γ=2,8) không có trong repo, muốn có thì làm theo cách B.

### Cách B: chạy lại toàn bộ (cần GPU)

Tất cả lệnh dưới đây chạy trong `value_aware_squeezed_project/scripts/`. Nên dùng `tmux` vì mỗi seed × γ mất khoảng 4 giờ.

```
# 0. Xem còn thiếu gì (không chạy mô hình)
GAMMAS="2 4 8" DATASETS="qasper_val narrativeqa_val multifieldqa_en" bash run_repeat_vb.sh --kiem_tra

# 1. Quét γ trên val
#    SQ (threshold, có chuẩn hoá -bn):
GAMMAS="2 4 8" DATASETS="qasper_val narrativeqa_val multifieldqa_en" bash run_repeat_vb.sh
#    ClusterKV (budget):
SQ_SELECT_MODE=budget SQ_BOOST_NORM=0 GAMMAS="2 4 8" \
  DATASETS="qasper_val narrativeqa_val multifieldqa_en" bash run_repeat_vb.sh

# 2. Test với γ đã chọn
GAMMAS=2 DATASETS="qasper narrativeqa multifieldqa_en" bash run_repeat_vb.sh
SQ_SELECT_MODE=budget SQ_BOOST_NORM=0 GAMMAS=4 DATASETS="qasper narrativeqa multifieldqa_en" bash run_repeat_vb.sh

# 3. Tổng hợp (không chạy mô hình) -> ket_qua_vb/ và ket_qua_vb_budget/
GAMMAS="2 4 8" bash run_repeat_vb.sh --tong_hop
SQ_SELECT_MODE=budget SQ_BOOST_NORM=0 GAMMAS="2 4 8" bash run_repeat_vb.sh --tong_hop
```

Danh sách giá trị phải để trong dấu nháy: `GAMMAS="2 4 8"`. Viết `GAMMAS=2 4 8` sẽ báo lỗi `4: command not found`.

Biến môi trường chính của `run_repeat_vb.sh`:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `SEEDS` | `0 1 2` | Seed phân cụm |
| `PCTS` | `0.7 0.8 0.9` | Mức nén |
| `GAMMAS` | `4` | Danh sách γ |
| `GAMMA_LAYERS` | `0,1` | Layer được boost |
| `SQ_SELECT_MODE` | `threshold` | `threshold` = SQ, `budget` = ClusterKV |
| `SQ_BOOST_NORM` | `1` | Chuẩn hoá hệ số boost theo head (dùng cho SQ). Với ClusterKV đặt `0` |
| `FULL_KV` | `pred_baseline` | Thư mục Full KV dùng để tính độ gần |
| `XOA_CUM` / `MIN_GB` | `1` / `40` | Xoá thư mục cụm sau khi xong; dừng khi ổ trống dưới `MIN_GB` GB |

Repo chỉ đẩy lên 13 thư mục dự đoán mà bài báo dùng (khoảng 19 MB, nằm trong `SqueezedAttention-main/LongBench/`). Có 13 thư mục này là chạy lại được bước 3 (`--tong_hop`) mà không cần GPU:
`pred_baseline`, `pred_s{0,1,2}_thr`, `pred_s{0,1,2}_bgt`, `pred_E1_b0_g2_s{0,1,2}-bn_thr_gl0-1`, `pred_E1_b0_g4_s{0,1,2}_bgt_gl0-1`.
Các thư mục dự đoán khác (quét γ trên val) chỉ có trên server.

Tên thư mục dự đoán:
- `pred_E1_b0_g<γ>_s<seed>[-bn]_{thr|bgt}_gl0-1`: có boost.
- `pred_s<seed>_{thr|bgt}`: SQ gốc, γ = 0.
- `pred_baseline`: Full KV.

## Ba chỗ trong code thực hiện phương pháp

1. **Gate layer 0–1.** Trong `patches/offline_clustering_value_aware.py`, `BOOST_LAYERS = (0, 1)` đặt σ̃ = 0 ở mọi layer khác ngay khi gom cụm. Vì vậy ngưỡng T được hiệu chuẩn trên đúng các điểm dùng lúc suy luận. `SQ_GAMMA_LAYERS` trong `modeling_llama.py` gate thêm một lần nữa lúc suy luận.
2. **Chuẩn hoá `-bn`** (`SQ_BOOST_NORM=1`, chỉ dùng cho SQ). Trong mỗi head, chia `(1 + γσ̃)` cho trung bình của nó có trọng số theo kích thước cụm. Kết quả được ghi lại thành `σ' = ((1+γσ̃)/TB − 1)/γ`. Nhờ vậy boost chỉ đổi thứ hạng cụm trong một head, không đổi tổng điểm của head, nên không chuyển token giữa các layer qua ngưỡng chung T.
3. **Ngưỡng T.** `value_aware/threshold.py` lấy một quantile chung cho mọi layer và head, giống `run_global_threshold` của repo gốc, nhưng tính trên điểm đã có boost.


