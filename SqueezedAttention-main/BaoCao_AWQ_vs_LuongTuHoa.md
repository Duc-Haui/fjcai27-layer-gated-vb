# BÁO CÁO KỸ THUẬT
# So Sánh AWQ và Lượng Tử Hóa Thông Thường trong Môi Trường FP16

> **Dự án**: SqueezedAttention — Tối ưu hóa Inference cho LLM  
> **Model tham chiếu**: LLaMA-2-7B-32K (~7B parameters)  
> **Ngày**: 23/08/2026

---

## TÓM TẮT — Tại Sao Chọn AWQ?

### Vấn đề cần giải quyết

Model LLaMA-2-7B ở dạng gốc (FP16) nặng **~13.5 GB** — riêng weights đã chiếm gần hết GPU 16GB, và **không thể chạy** trên GPU 8GB. Cần nén model lại.

### Hai cách nén (quantize) phổ biến

| | RTN (nén thông thường) | AWQ (nén thông minh) |
|---|---|---|
| **Cách làm** | Nén tất cả weights như nhau, không phân biệt | Phân tích xem weight nào quan trọng, bảo vệ chúng khi nén |
| **Kích thước sau nén** | ~3.5 GB | ~3.5 GB |
| **Mất chất lượng** | **~15%** — output dễ sai, lỗi tích lũy ở context dài | **~2.4%** — gần như giữ nguyên chất lượng gốc |

### Tại sao AWQ tốt hơn — giải thích đơn giản

Hãy tưởng tượng model có hàng tỷ "ô nhớ" (weights). Trong đó, **~1% ô nhớ cực kỳ quan trọng** — chúng quyết định chất lượng câu trả lời.

- **RTN**: Nén tất cả ô nhớ cùng một cách → những ô quan trọng bị méo → output kém.
- **AWQ**: Tìm ra 1% ô quan trọng đó (bằng cách thử chạy model trên dữ liệu mẫu), rồi **bảo vệ chúng** khi nén → output gần như gốc.

**Cùng kích thước 3.5 GB, nhưng AWQ chất lượng vượt trội hơn hẳn RTN.**

### Kết quả thực tế

- **GPU 16GB**: FP16 chỉ xử lý ~3,600 tokens → AWQ xử lý **~23,600 tokens** (tăng 6.6x)
- **GPU 8GB**: FP16 không chạy được → AWQ xử lý **~7,600 tokens** (từ bất khả thi → khả thi)
- **Perplexity**: FP16 = 5.47 → AWQ = 5.60 (gần bằng) → RTN = 6.30 (tệ hơn nhiều)

---

## MỤC LỤC

1. [Lý Thuyết](#1-lý-thuyết)
   - 1.1. FP16 (Half Precision)
   - 1.2. Lượng Tử Hóa Thông Thường (RTN)
   - 1.3. AWQ (Activation-aware Weight Quantization)
   - 1.4. KV Cache trong Môi Trường FP16
2. [Tại Sao Sử Dụng AWQ?](#2-tại-sao-sử-dụng-awq-thay-vì-lượng-tử-hóa-thông-thường)
3. [Ưu Điểm AWQ](#3-ưu-điểm-của-awq-so-với-lượng-tử-hóa-thông-thường)
4. [Phân Tích VRAM Trên GPU 16GB và 8GB](#4-phân-tích-vram-trên-gpu-16gb-và-8gb)
   - 4.1. Memory Budget Tổng Quan
   - 4.2. **So Sánh Chi Tiết Ở Mức 5,000 Tokens**
   - 4.3. GPU 16GB VRAM — Token Limits
   - 4.4. GPU 8GB VRAM — Token Limits
   - 4.5. Bảng Tổng Hợp
5. [Kết Luận và Khuyến Nghị](#5-kết-luận-và-khuyến-nghị)

---

## 1. Lý Thuyết

### 1.1. FP16 (Full Precision — Half Precision)

FP16 (Float16) là định dạng số thực dấu phẩy động 16-bit, sử dụng:
- **1 bit** cho dấu (sign)
- **5 bit** cho số mũ (exponent)
- **10 bit** cho phần định trị (mantissa)

Trong ngữ cảnh LLM, FP16 là "baseline precision" phổ biến nhất cho inference:

| Thuộc tính | Giá trị |
|---|---|
| Kích thước mỗi tham số | **2 bytes** |
| Phạm vi giá trị | ±65,504 |
| Độ chính xác tương đối | ~0.1% |
| Model 7B params (FP16) | **~13.5 GB** |

**Công thức tính memory cho model FP16:**

```
Memory_model = num_params × 2 bytes
Ví dụ LLaMA-2-7B: 6.74 × 10⁹ × 2 = 13.48 GB
```

---

### 1.2. Lượng Tử Hóa Thông Thường (RTN — Round-to-Nearest)

Lượng tử hóa thông thường (RTN) là phương pháp đơn giản nhất để giảm precision. Nguyên lý: ánh xạ giá trị float sang số nguyên gần nhất trong phạm vi bit đích.

**Công thức RTN:**

```
W_quant    = round(W / scale) + zero_point
W_dequant  = (W_quant - zero_point) × scale
scale      = (max(W) - min(W)) / (2ⁿ - 1)
```

Trong đó:
- `W`: weight gốc (FP16)
- `scale`: hệ số chia — tính từ min/max của weight tensor
- `zero_point`: điểm zero ánh xạ
- `n`: số bit đích (thường 4-bit hoặc 8-bit)

**Quy trình RTN:**

```
Weights FP16 (2 bytes/param)
    ↓
Tính scale & zero_point (per-channel hoặc per-tensor)
    ↓
Round to Nearest Integer 4-bit
    ↓
Weights INT4 (0.5 bytes/param)
```

**⚠️ Vấn đề của RTN:**
- Xử lý mọi weight **như nhau** — không phân biệt weight quan trọng và weight ít quan trọng
- Khi quantize xuống 4-bit, lỗi làm tròn (rounding error) có thể rất lớn ở một số channels
- Channels có **dynamic range lớn** bị méo nghiêm trọng, gây suy giảm chất lượng output

---

### 1.3. AWQ (Activation-aware Weight Quantization)

AWQ là phương pháp lượng tử hóa "thông minh" được đề xuất bởi **Lin et al. (MIT, 2024)**, dựa trên quan sát then chốt:

> **⚠️ Quan sát cốt lõi**: Không phải tất cả các weight đều quan trọng như nhau. Một tập nhỏ weight (~1%) tương ứng với **activation channels có magnitude lớn** đóng vai trò quyết định chất lượng output.

**Nguyên lý AWQ — 4 bước:**

```
Bước 1 (Calibration): Chạy forward pass trên calibration data
                       (pileval dataset, ~512 samples)
                       → Thu thập activation tensors
    ↓
Bước 2 (Phân tích):   Xác định channels nào có activation magnitude lớn
                       (channels quan trọng ~1%)
    ↓
Bước 3 (Scaling):     Áp dụng per-channel scaling factor s
                       - s lớn cho channels quan trọng → bảo vệ precision
                       - s nhỏ cho channels bình thường → tiết kiệm bits
    ↓
Bước 4 (Quantize):    Quantize weights đã scale sang 4-bit
                       → Rescale khi inference
    ↓
Kết quả:              Model AWQ 4-bit (~3.5 GB)
```

**Công thức toán học AWQ:**

Thay vì quantize trực tiếp weight `W`, AWQ áp dụng **per-channel scaling factor** `s`:

```
RTN thông thường:  Q(W) = Δ · Round(W / Δ)
AWQ với scaling:   Q(s·W) / s = Δ' · Round(s·W / Δ') / s

Tối ưu hóa scaling factor:
    s* = argmin_s || Q(diag(s)·W) · diag(s)⁻¹ · X − W·X ||²

Trong đó X là activation tensor từ calibration data.
```

---

### 1.4. KV Cache trong Môi Trường FP16

Ngoài memory cho weights, inference cần **KV Cache** để lưu trữ Key và Value tensors. KV Cache tăng tuyến tính theo sequence length.

**Công thức KV Cache:**

```
KV_bytes_per_token = 2 × num_layers × (num_kv_heads × head_dim) × precision_bytes
```

| Model | Layers | KV Heads | Head Dim | KV/token (FP16) | KV/token (INT8) |
|---|---|---|---|---|---|
| LLaMA-2-7B-32K (MHA) | 32 | 32 | 128 | **512 KB** | **256 KB** |
| LLaMA-3-8B (GQA 4:1) | 32 | 8 | 128 | **128 KB** | **64 KB** |

**Bảng KV Cache theo Sequence Length (LLaMA-2-7B-32K):**

| Sequence Length | KV Cache (FP16) | KV Cache (INT8) |
|---|---|---|
| 1,024 tokens | 512 MB | 256 MB |
| 2,048 tokens | 1.00 GB | 512 MB |
| **5,000 tokens** | **2.44 GB** | **1.22 GB** |
| 8,192 tokens | 4.00 GB | 2.00 GB |
| 16,384 tokens | 8.00 GB | 4.00 GB |
| 32,768 tokens | 16.00 GB | 8.00 GB |

> **📝 Ghi chú**: Trong chiến lược AWQ + Unquantized KV Cache (project SqueezedAttention), **weights được quantize 4-bit** nhưng **KV cache giữ nguyên FP16** để bảo toàn chất lượng attention.

---

## 2. Tại Sao Sử Dụng AWQ Thay Vì Lượng Tử Hóa Thông Thường?

### 2.1. Bảo Toàn Chất Lượng Output

| Phương pháp | Perplexity (WikiText-2) | Suy giảm so với FP16 |
|---|---|---|
| FP16 (baseline) | ~5.47 | — |
| **AWQ 4-bit** | **~5.60** | **+0.13 (~2.4%)** |
| RTN 4-bit | ~6.30 | +0.83 (~15.2%) |
| GPTQ 4-bit | ~5.65 | +0.18 (~3.3%) |

AWQ chỉ suy giảm **~2.4% perplexity** so với FP16, trong khi RTN suy giảm tới **~15.2%**.

### 2.2. Không Cần Backpropagation (Chỉ Forward Pass)

| Phương pháp | Cần Training? | Calibration Data? | Thời gian |
|---|---|---|---|
| RTN | Không | Không | Vài phút |
| **AWQ** | **Không** | **Có (~512 samples)** | **~1-2 giờ** |
| GPTQ | Không | Có (cần hessian) | ~2-4 giờ |
| QAT | Có (full training) | Có (full dataset) | Nhiều giờ/ngày |

AWQ chỉ cần chạy **forward pass** trên calibration dataset nhỏ (mặc định: `pileval` từ MIT), không cần gradient hay backpropagation.

### 2.3. Giải Quyết Vấn Đề Outlier Channels

Trong LLM, một số channels có activation magnitude **cực lớn** (outliers). RTN xử lý tất cả channels đều nhau:

```
Channel bình thường: giá trị [-1, +1]     → quantize 4-bit ✓ chính xác
Channel outlier:     giá trị [-100, +100]  → quantize 4-bit ✗ mất precision nghiêm trọng
```

AWQ phát hiện và **bảo vệ** các outlier channels bằng scaling factor, giữ precision cao cho channels quan trọng nhất.

### 2.4. Tương Thích Với Hardware Inference

AWQ sử dụng **GEMM kernel** (General Matrix Multiply) đã được tối ưu cho GPU:

```python
# Cấu hình AWQ trong project (quantize_awq.py)
quant_config = {
    "zero_point": True,        # Sử dụng zero point → chính xác hơn
    "q_group_size": 128,       # 128 weights/group — cân bằng size/quality
    "w_bit": 4,                # 4-bit quantization
    "version": "GEMM"          # GEMM kernel — tối ưu cho inference NVIDIA GPU
}
```

---

## 3. Ưu Điểm của AWQ So Với Lượng Tử Hóa Thông Thường

### 3.1. Bảng So Sánh Tổng Hợp

| Tiêu chí | AWQ 4-bit | RTN 4-bit (thông thường) | FP16 (gốc) |
|---|---|---|---|
| **Kích thước model** | ~3.5 GB | ~3.5 GB | ~13.5 GB |
| **Tỷ lệ nén** | ~3.9x | ~3.9x | 1x |
| **Perplexity (WikiText-2)** | ~5.60 | ~6.30 | ~5.47 |
| **Suy giảm chất lượng** | ≤3% | 10-20% | 0% |
| **Tốc độ inference** | Nhanh hơn FP16 ~1.5-2x | Nhanh hơn FP16 ~1.5x | Baseline |
| **Hỗ trợ hardware** | NVIDIA GPU (GEMM) | Phổ biến | Tất cả |
| **Cần calibration** | Có (~512 samples) | Không | Không |
| **Thời gian quantize** | 1-2 giờ | Vài phút | — |
| **KV Cache precision** | FP16 (unquantized) | FP16 | FP16 |

### 3.2. Ưu Điểm Chi Tiết

**✓ 1. Chất lượng gần như FP16**
- Accuracy trên benchmarks (LongBench, MMLU, etc.) chỉ giảm 1-3%
- Output coherent — không bị hallucination hay lỗi logic do quantization
- Long context quality — đặc biệt quan trọng với LLaMA-2-7B-32K (context 32K tokens)

**✓ 2. Giảm 75% Memory cho Weights**
```
FP16:  6.74B params × 2 bytes     = 13.48 GB
AWQ:   6.74B params × 0.5 bytes   ≈ 3.5 GB (+ overhead ~150MB)
Tiết kiệm: ~10 GB (~74%)
```

**✓ 3. Tăng Tốc Inference**
- Ít bytes cần đọc từ GPU memory → giảm **memory bandwidth bottleneck**
- **Prefill** (xử lý input): nhanh hơn 1.3-1.5x
- **Decode** (sinh token): nhanh hơn 1.5-2x
- Kết hợp với **SDPA attention**: thêm 10-30% tốc độ

**✓ 4. Kết Hợp Tốt Với KV Cache Optimizations**

Chiến lược trong project SqueezedAttention:
```
Weights: AWQ 4-bit (giảm ~75% memory)
    +
KV Cache: FP16 unquantized (bảo toàn chất lượng attention)
    +
Attention: SDPA (memory-efficient tiled attention)
```

**✓ 5. Quy Trình Quantize Đơn Giản**
```bash
python quantize_awq.py \
    --model_path /path/to/LLaMA-2-7B-32K \
    --output_path /path/to/LLaMA-2-7B-32K-AWQ \
    --w_bit 4 \
    --q_group_size 128
```

---

## 4. Phân Tích VRAM Trên GPU 16GB và 8GB

### 4.1. Memory Budget Tổng Quan

**Tổng VRAM cần thiết:**

```
Total VRAM = Memory_weights + Memory_KV_cache + Memory_overhead
```

Trong đó:
- `Memory_overhead` ≈ 0.7 GB (CUDA context, activations, buffers)
- `KV Cache per token (LLaMA-2-7B, FP16)` = 512 KB (524,288 bytes)
- `KV Cache per token (LLaMA-2-7B, INT8)` = 256 KB (262,144 bytes)

---

### 4.2. ⭐ So Sánh Chi Tiết Ở Mức 5,000 Tokens

Phần này phân tích chi tiết tổng VRAM tiêu thụ khi xử lý **5,000 tokens** cho cả 3 phương pháp.

#### Bảng 4.2a: Phân tích VRAM tại 5,000 tokens (KV Cache FP16)

| Thành phần | FP16 (gốc) | RTN 4-bit | AWQ 4-bit |
|---|---|---|---|
| **Weights** | 13.50 GB | 3.50 GB | 3.50 GB |
| **Overhead (CUDA)** | 0.70 GB | 0.70 GB | 0.70 GB |
| **KV Cache (5,000 tokens, FP16)** | 2.44 GB | 2.44 GB | 2.44 GB |
| **═══ TỔNG VRAM CẦN THIẾT ═══** | **16.64 GB** | **6.64 GB** | **6.64 GB** |
| Vừa GPU 16GB? | ❌ KHÔNG (vượt 0.64 GB) | ✅ Vừa | ✅ Vừa |
| Vừa GPU 8GB? | ❌ KHÔNG | ✅ Vừa | ✅ Vừa |
| VRAM còn dư (16GB) | — | 9.36 GB | 9.36 GB |
| VRAM còn dư (8GB) | — | 1.36 GB | 1.36 GB |

#### Bảng 4.2b: So sánh chất lượng tại 5,000 tokens

| Tiêu chí | FP16 (gốc) | RTN 4-bit | AWQ 4-bit |
|---|---|---|---|
| **Perplexity** | ~5.47 (tốt nhất) | ~6.30 (kém) | ~5.60 (gần FP16) |
| **VRAM tổng** | 16.64 GB | 6.64 GB | 6.64 GB |
| **Tiết kiệm vs FP16** | — | 10.0 GB (60%) | 10.0 GB (60%) |
| **Chạy được trên 16GB?** | ❌ | ✅ | ✅ |
| **Chạy được trên 8GB?** | ❌ | ✅ | ✅ |
| **Inference speed vs FP16** | 1x (baseline) | ~1.5x | ~1.5-2x |
| **Chất lượng long context** | Tốt nhất | Kém (lỗi tích lũy) | Tốt (gần FP16) |

#### Bảng 4.2c: AWQ + INT8 KV Cache tại 5,000 tokens

| Cấu hình | Weights | KV Cache | Overhead | Tổng VRAM | Vừa 8GB? |
|---|---|---|---|---|---|
| FP16 + FP16 KV | 13.50 GB | 2.44 GB | 0.70 GB | **16.64 GB** | ❌ |
| AWQ + FP16 KV | 3.50 GB | 2.44 GB | 0.70 GB | **6.64 GB** | ✅ |
| AWQ + INT8 KV | 3.50 GB | 1.22 GB | 0.70 GB | **5.42 GB** | ✅ |

> **⚠️ PHÂN TÍCH QUAN TRỌNG TẠI 5,000 TOKENS:**
>
> - **FP16 gốc**: Cần 16.64 GB → **KHÔNG vừa cả GPU 16GB** (vượt 0.64 GB!) và hoàn toàn không thể trên 8GB.
> - **RTN 4-bit**: Cần 6.64 GB → vừa cả 16GB và 8GB, **NHƯNG chất lượng kém** (perplexity ~6.30, suy giảm ~15%).
> - **AWQ 4-bit**: Cần 6.64 GB → vừa cả 16GB và 8GB, **chất lượng gần FP16** (perplexity ~5.60, suy giảm chỉ ~2.4%).
> - **AWQ + INT8 KV**: Chỉ cần 5.42 GB → dư dả trên 8GB, còn thừa 2.58 GB cho batch processing.
>
> **Kết luận**: Ở mức 5,000 tokens, AWQ và RTN có cùng mức VRAM nhưng **AWQ chất lượng vượt trội hơn hẳn**.

---

### 4.3. GPU 16GB VRAM — Token Limits

Ví dụ GPU: NVIDIA T4, RTX 4060 Ti 16GB, A4000, Quadro P5000

| Phương pháp | Weight Mem | VRAM cho KV | Max Tokens (FP16 KV) | Max Tokens (INT8 KV) |
|---|---|---|---|---|
| FP16 (gốc) | 13.5 GB | 1.8 GB | ~3,600 | ~7,200 |
| RTN 4-bit | 3.5 GB | 11.8 GB | ~23,600 | ~47,200 |
| **AWQ 4-bit** | **3.5 GB** | **11.8 GB** | **~23,600** | **~47,200** |

> **💡 Ghi chú**: AWQ trên 16GB VRAM: xử lý tới ~23,600 tokens (FP16 KV) hoặc ~47,200 tokens (INT8 KV) — tăng **~6.6x** so với FP16 gốc!

### 4.4. GPU 8GB VRAM — Token Limits

Ví dụ GPU: RTX 3060 8GB, RTX 4060, RTX 3070 LHR

| Phương pháp | Weight Mem | VRAM cho KV | Max Tokens (FP16 KV) | Max Tokens (INT8 KV) |
|---|---|---|---|---|
| FP16 (gốc) | 13.5 GB | ❌ Không đủ | ❌ Không thể | ❌ Không thể |
| RTN 4-bit | 3.5 GB | 3.8 GB | ~7,600 | ~15,200 |
| **AWQ 4-bit** | **3.5 GB** | **3.8 GB** | **~7,600** | **~15,200** |

> **⚠️ Cảnh báo**: FP16 KHÔNG THỂ chạy trên GPU 8GB — model weights đã chiếm 13.5 GB, vượt quá tổng VRAM. AWQ là giải pháp duy nhất khả thi.

---

### 4.5. Bảng Tổng Hợp: Token Limits và Tăng Giới Hạn

#### Bảng tổng hợp tất cả scenarios:

| GPU | Phương pháp | Weight | KV Budget | Max Tokens (FP16 KV) | Max Tokens (INT8 KV) | Khả thi? |
|---|---|---|---|---|---|---|
| **16 GB** | FP16 (gốc) | 13.5 GB | 1.8 GB | ~3,600 | ~7,200 | ⚠️ Rất hạn chế |
| **16 GB** | RTN 4-bit | 3.5 GB | 11.8 GB | ~23,600 | ~47,200 | ⚠️ Chất lượng kém |
| **16 GB** | **AWQ 4-bit** | **3.5 GB** | **11.8 GB** | **~23,600** | **~47,200** | **✅ Tối ưu** |
| **8 GB** | FP16 (gốc) | 13.5 GB | — | ❌ | ❌ | ❌ Không thể |
| **8 GB** | RTN 4-bit | 3.5 GB | 3.8 GB | ~7,600 | ~15,200 | ⚠️ Chất lượng kém |
| **8 GB** | **AWQ 4-bit** | **3.5 GB** | **3.8 GB** | **~7,600** | **~15,200** | **✅ Tối ưu** |

#### Tăng giới hạn token:

| GPU VRAM | FP16 → AWQ (FP16 KV) | FP16 → AWQ (INT8 KV) |
|---|---|---|
| **16 GB** | 3,600 → 23,600 **(+6.6x)** | 3,600 → 47,200 **(+13.1x)** |
| **8 GB** | ❌ → 7,600 **(từ bất khả thi → khả thi)** | ❌ → 15,200 |

---

## 5. Kết Luận và Khuyến Nghị

### 5.1. Kết Luận

| # | Kết luận |
|---|---|
| 1 | AWQ giảm **~75% memory** cho weights (13.5 GB → 3.5 GB) với **≤3% suy giảm chất lượng** |
| 2 | So với RTN thông thường, AWQ có cùng tỷ lệ nén nhưng **chất lượng tốt hơn đáng kể** (~5.60 vs ~6.30 perplexity) |
| 3 | Tại **5,000 tokens**: FP16 cần 16.64 GB (**không vừa 16GB**), AWQ chỉ cần **6.64 GB** — tiết kiệm 10.0 GB |
| 4 | Trên **GPU 16GB**, AWQ tăng giới hạn token từ ~3,600 lên **~23,600** (FP16 KV) hoặc **~47,200** (INT8 KV) |
| 5 | Trên **GPU 8GB**, AWQ là giải pháp **duy nhất khả thi** để chạy LLaMA-2-7B, hỗ trợ **7,600-15,200 tokens** |
| 6 | Kết hợp **AWQ + FP16 KV cache + SDPA** (project SqueezedAttention) là chiến lược tối ưu nhất cho inference |

### 5.2. Khuyến Nghị Thực Tiễn

| GPU | Khuyến nghị |
|---|---|
| **16 GB VRAM** | Sử dụng **AWQ 4-bit + FP16 KV cache + SDPA**. Đủ cho hầu hết use cases long-context (≤23K tokens). Nếu cần >23K tokens, chuyển KV cache sang INT8. |
| **8 GB VRAM** | **Bắt buộc dùng AWQ 4-bit**. Kết hợp INT8 KV cache nếu cần >7.6K tokens. Cân nhắc GQA models (như LLaMA-3) để giảm thêm KV cache. |
| **Batch inference** | AWQ cho phép tăng batch size nhờ tiết kiệm weight memory — hữu ích cho serving nhiều requests đồng thời. |

---

## Phụ Lục A: Tham Số Quantization trong Project

Cấu hình AWQ sử dụng trong `quantize_awq.py`:

```python
quant_config = {
    "zero_point": True,         # Sử dụng zero point → độ chính xác cao hơn
    "q_group_size": 128,        # 128 weights/group — cân bằng tốt giữa size và quality
    "w_bit": 4,                 # 4-bit quantization
    "version": "GEMM"           # GEMM kernel — tối ưu inference trên NVIDIA GPU
}
```

## Phụ Lục B: Chiến Lược AWQ + Unquantized KV Cache

Như implement trong `experiment_awq_unquantized_cache.py`:

```
┌──────────────────────────────────────────────────────────┐
│          AWQ + Unquantized KV Cache Strategy             │
├──────────────────────────────────────────────────────────┤
│  Weights:    AWQ 4-bit  (giảm ~75% memory)              │
│  KV Cache:   FP16       (bảo toàn chất lượng attention)  │
│  Attention:  SDPA       (tiled, memory-efficient)        │
├──────────────────────────────────────────────────────────┤
│  → Kết hợp tiết kiệm memory VÀ bảo toàn chất lượng     │
└──────────────────────────────────────────────────────────┘
```

## Phụ Lục C: Tham Khảo

1. **AWQ Paper**: Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", MLSys 2024.
2. **AutoAWQ**: https://github.com/casper-hansen/AutoAWQ
3. **SqueezedAttention**: Coleman et al., "Squeezed Attention: Accelerating Long Context Length LLM Inference", 2024.
