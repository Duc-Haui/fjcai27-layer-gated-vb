# Tại Sao Chọn AWQ?

## Bài toán mình đang giải quyết

Mình dùng model LLaMA-2-7B-32K (7 tỷ tham số). Ở dạng gốc FP16, nó nặng **~13.5 GB** — riêng weights đã gần hết GPU 16GB, còn GPU 8GB thì không chạy nổi. Mà mình còn cần VRAM cho KV cache nữa, nên bắt buộc phải **nén (quantize) model lại**.

Câu hỏi đặt ra: nén bằng cách nào?

---

## Hai cách nén phổ biến

### Cách 1 — RTN (Round-to-Nearest): nén "thô"

RTN nén tất cả weights giống nhau — không quan tâm weight nào quan trọng, weight nào không. Nó đơn giản lấy mỗi giá trị, làm tròn xuống 4-bit, xong.

**Ưu điểm**: nhanh, chỉ mất vài phút.  
**Nhược điểm**: chất lượng giảm nặng — perplexity tăng ~15%, và khi xử lý context dài thì lỗi tích lũy rất rõ.

### Cách 2 — AWQ (Activation-aware Weight Quantization): nén "thông minh"

AWQ dựa trên một quan sát quan trọng: **không phải tất cả weights đều quan trọng như nhau**. Chỉ khoảng 1% weights thực sự quyết định chất lượng output.

AWQ hoạt động thế này:
1. Chạy thử model trên một bộ dữ liệu nhỏ (~512 mẫu) để xem channels nào có activation lớn
2. Đánh dấu ~1% channels quan trọng nhất
3. Khi nén, **bảo vệ** những channels đó (giữ precision cao), còn lại nén bình thường
4. Kết quả: model 4-bit ~3.5 GB, chất lượng gần như gốc

**Nhược điểm duy nhất**: mất 1-2 giờ để quantize (vì phải chạy calibration).

---

## Tại sao mình chọn AWQ mà không chọn RTN?

Rất đơn giản: **cùng kích thước 3.5 GB, nhưng chất lượng khác nhau rõ rệt.**

| | RTN 4-bit | AWQ 4-bit |
|---|---|---|
| Kích thước | ~3.5 GB | ~3.5 GB |
| Perplexity (thấp = tốt) | ~6.30 (tệ) | ~5.60 (gần gốc 5.47) |
| Mất chất lượng so với gốc | ~15% | ~2.4% |
| Context dài | Lỗi tích lũy, output kém | Ổn định, gần FP16 |
| Tốc độ inference | Nhanh hơn FP16 ~1.5x | Nhanh hơn FP16 ~1.5-2x |

Không có lý do gì để chọn RTN khi AWQ cho kết quả tốt hơn hẳn mà kích thước y hệt.

---

## Giải thích cho người mới

Hãy hình dung model có hàng tỷ "ô nhớ". Mỗi ô lưu một con số, và khi nén từ 16-bit xuống 4-bit, mỗi con số bị làm tròn → mất chính xác.

Vấn đề là: **có ~1% ô nhớ cực kỳ quan trọng** — nếu chúng bị làm tròn sai, cả câu trả lời sẽ sai.

- **RTN** không biết ô nào quan trọng → nén hết như nhau → những ô quan trọng bị méo → output kém.
- **AWQ** chạy thử model trước để tìm ra đâu là 1% ô quan trọng đó → khi nén, nó **bảo vệ** chúng → output gần như gốc.

Đó là toàn bộ ý tưởng. Không phức tạp hơn thế.

---

## Kết quả thực tế trong project

### VRAM tiêu thụ tại 5,000 tokens

| | FP16 (gốc) | AWQ 4-bit |
|---|---|---|
| Weights | 13.50 GB | 3.50 GB |
| KV Cache | 2.44 GB | 2.44 GB |
| Overhead | 0.70 GB | 0.70 GB |
| **Tổng** | **16.64 GB** | **6.64 GB** |
| Vừa GPU 16GB? | ❌ (vượt 0.64 GB) | ✅ |
| Vừa GPU 8GB? | ❌ | ✅ |

### Số token xử lý được

- **GPU 16GB**: FP16 chỉ xử lý ~3,600 tokens → AWQ lên **~23,600 tokens** (tăng 6.6x)
- **GPU 8GB**: FP16 không chạy nổi → AWQ xử lý **~7,600 tokens** (từ bất khả thi → khả thi)

---

## Tóm lại

Mình chọn AWQ vì:

1. **Cùng mức nén** với RTN (13.5 GB → 3.5 GB) nhưng **chất lượng tốt hơn hẳn**
2. **Chạy được trên GPU 8GB** — FP16 gốc thì không
3. **Tăng context length** lên 6.6x trên GPU 16GB
4. **Kết hợp tốt** với KV cache FP16 và SDPA attention trong SqueezedAttention
5. **Quy trình đơn giản** — chỉ cần forward pass, không cần training lại model
