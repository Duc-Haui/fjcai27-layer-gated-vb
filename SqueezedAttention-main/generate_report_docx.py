"""
Script tạo báo cáo Word (.docx) so sánh AWQ vs Lượng tử hóa thông thường.
Chạy: python generate_report_docx.py
"""

import os
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml

# ─── Helpers ──────────────────────────────────────────────────────────────────

def set_cell_shading(cell, color_hex):
    """Đặt màu nền cho ô trong bảng."""
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)


def add_styled_table(doc, headers, rows, col_widths=None, header_color="1F4E79", stripe=True):
    """Tạo bảng với header có màu và striping."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'

    # Header
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_shading(cell, header_color)

    # Data rows
    for r_idx, row_data in enumerate(rows):
        for c_idx, val in enumerate(row_data):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            run = p.add_run(str(val))
            run.font.size = Pt(10)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if stripe and r_idx % 2 == 1:
                set_cell_shading(cell, "D6E4F0")

    # Column widths
    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Cm(w)

    return table


def add_heading_styled(doc, text, level=1):
    """Thêm heading."""
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
    return heading


def add_note_box(doc, text, box_type="NOTE"):
    """Thêm hộp ghi chú."""
    icons = {"NOTE": "📝", "TIP": "💡", "IMPORTANT": "⚠️", "WARNING": "🔴"}
    colors = {"NOTE": "D6E4F0", "TIP": "D5F5E3", "IMPORTANT": "FCF3CF", "WARNING": "FADBD8"}
    icon = icons.get(box_type, "📝")
    color = colors.get(box_type, "D6E4F0")

    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.rows[0].cells[0]
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(f"{icon}  {box_type}: ")
    run.bold = True
    run.font.size = Pt(10)
    run2 = p.add_run(text)
    run2.font.size = Pt(10)
    set_cell_shading(cell, color)
    doc.add_paragraph()


# ─── KV Cache Calculator ─────────────────────────────────────────────────────

def calc_kv_per_token(num_layers, num_kv_heads, head_dim, precision_bytes=2):
    return 2 * num_layers * (num_kv_heads * head_dim) * precision_bytes

def calc_max_tokens(vram_gb, weight_gb, overhead_gb, kv_per_token_bytes):
    available = (vram_gb - weight_gb - overhead_gb) * (1024**3)
    if available <= 0:
        return 0
    return int(available / kv_per_token_bytes)

def calc_total_vram_at_tokens(weight_gb, overhead_gb, kv_per_token_bytes, num_tokens):
    kv_total_gb = (kv_per_token_bytes * num_tokens) / (1024**3)
    return weight_gb + overhead_gb + kv_total_gb

def bytes_to_human(b):
    if b < 1024**2:
        return f"{b/1024:.2f} KB"
    elif b < 1024**3:
        return f"{b/(1024**2):.2f} MB"
    return f"{b/(1024**3):.2f} GB"


# ─── Main Report ─────────────────────────────────────────────────────────────

def main():
    doc = Document()

    # ─── Page Setup ───
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    # ─── Default font ───
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)

    # ════════════════════════════════════════════════════════════════════
    # TRANG BÌA
    # ════════════════════════════════════════════════════════════════════
    for _ in range(6):
        doc.add_paragraph()

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("BÁO CÁO KỸ THUẬT")
    run.bold = True
    run.font.size = Pt(26)
    run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("So Sánh AWQ và Lượng Tử Hóa Thông Thường\ntrong Môi Trường FP16")
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor(0x2E, 0x86, 0xC1)

    doc.add_paragraph()
    doc.add_paragraph()

    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = info.add_run("Dự án: SqueezedAttention — Tối ưu hóa Inference cho LLM\n"
                       "Model tham chiếu: LLaMA-2-7B-32K (~7B parameters)\n"
                       "Ngày: 23/08/2026")
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(0x56, 0x56, 0x56)

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════
    # MỤC LỤC
    # ════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "MỤC LỤC", level=1)
    toc_items = [
        "1. Lý Thuyết",
        "   1.1. FP16 (Half Precision)",
        "   1.2. Lượng Tử Hóa Thông Thường (RTN)",
        "   1.3. AWQ (Activation-aware Weight Quantization)",
        "   1.4. KV Cache trong Môi Trường FP16",
        "2. Tại Sao Sử Dụng AWQ?",
        "   2.1. Bảo Toàn Chất Lượng Output",
        "   2.2. Không Cần Backpropagation",
        "   2.3. Giải Quyết Outlier Channels",
        "   2.4. Tương Thích Hardware Inference",
        "3. Ưu Điểm AWQ So Với Lượng Tử Hóa Thông Thường",
        "   3.1. Bảng So Sánh Tổng Hợp",
        "   3.2. Ưu Điểm Chi Tiết",
        "4. Phân Tích VRAM Trên GPU 16GB và 8GB",
        "   4.1. Memory Budget Tổng Quan",
        "   4.2. So Sánh Ở Mức 5,000 Tokens",
        "   4.3. GPU 16GB VRAM — Token Limits",
        "   4.4. GPU 8GB VRAM — Token Limits",
        "   4.5. Bảng Tổng Hợp Token Limits",
        "5. Kết Luận và Khuyến Nghị",
    ]
    for item in toc_items:
        p = doc.add_paragraph(item)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.space_before = Pt(0)
        for run in p.runs:
            run.font.size = Pt(11)

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════
    # 1. LÝ THUYẾT
    # ════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "1. Lý Thuyết", level=1)

    # 1.1 FP16
    add_heading_styled(doc, "1.1. FP16 (Full Precision — Half Precision)", level=2)
    doc.add_paragraph(
        "FP16 (Float16) là định dạng số thực dấu phẩy động 16-bit, được sử dụng phổ biến "
        "trong inference LLM như baseline precision. Mỗi tham số chiếm 2 bytes."
    )
    doc.add_paragraph("Cấu trúc FP16: 1 bit dấu + 5 bit số mũ + 10 bit phần định trị.")
    doc.add_paragraph()

    add_styled_table(doc,
        ["Thuộc tính", "Giá trị"],
        [
            ["Kích thước mỗi tham số", "2 bytes"],
            ["Phạm vi giá trị", "±65,504"],
            ["Độ chính xác tương đối", "~0.1%"],
            ["Model 7B params (FP16)", "~13.5 GB"],
        ],
        col_widths=[8, 8]
    )
    doc.add_paragraph()

    doc.add_paragraph("Công thức tính memory cho model FP16:")
    p = doc.add_paragraph()
    run = p.add_run("    Memory_model = num_params × 2 bytes")
    run.font.name = 'Consolas'
    run.font.size = Pt(10)

    p = doc.add_paragraph()
    run = p.add_run("    Ví dụ LLaMA-2-7B: 6.74 × 10⁹ × 2 = 13.48 GB")
    run.font.name = 'Consolas'
    run.font.size = Pt(10)
    doc.add_paragraph()

    # 1.2 RTN
    add_heading_styled(doc, "1.2. Lượng Tử Hóa Thông Thường (RTN — Round-to-Nearest)", level=2)
    doc.add_paragraph(
        "Lượng tử hóa thông thường (RTN) là phương pháp đơn giản nhất để giảm precision "
        "của weights từ FP16 xuống INT4/INT8. Nguyên lý cơ bản: ánh xạ giá trị float sang "
        "số nguyên gần nhất trong phạm vi bit đích."
    )
    doc.add_paragraph()

    doc.add_paragraph("Công thức RTN:")
    formulas = [
        "    W_quant    = round(W / scale) + zero_point",
        "    W_dequant  = (W_quant - zero_point) × scale",
        "    scale      = (max(W) - min(W)) / (2ⁿ - 1)",
    ]
    for f in formulas:
        p = doc.add_paragraph()
        run = p.add_run(f)
        run.font.name = 'Consolas'
        run.font.size = Pt(10)
    doc.add_paragraph()

    doc.add_paragraph("Quy trình RTN:")
    steps_rtn = [
        "Bước 1: Lấy min/max của weight tensor (per-channel hoặc per-tensor)",
        "Bước 2: Tính scale và zero_point",
        "Bước 3: Áp dụng round() — làm tròn tới số nguyên gần nhất",
        "Bước 4: Pack vào INT4 (0.5 bytes/param)",
    ]
    for s in steps_rtn:
        doc.add_paragraph(s, style='List Bullet')
    doc.add_paragraph()

    add_note_box(doc, "RTN xử lý mọi weight như nhau — không phân biệt weight quan trọng "
                      "và weight ít quan trọng. Điều này gây suy giảm chất lượng nghiêm trọng "
                      "khi quantize xuống 4-bit.", "WARNING")

    # 1.3 AWQ
    add_heading_styled(doc, "1.3. AWQ (Activation-aware Weight Quantization)", level=2)
    doc.add_paragraph(
        "AWQ là phương pháp lượng tử hóa \"thông minh\" được đề xuất bởi Lin et al. (MIT, 2024). "
        "Thay vì xử lý mọi weight như nhau, AWQ phân tích activation patterns từ calibration data "
        "để xác định channels nào quan trọng, sau đó bảo vệ precision của các channels đó."
    )
    doc.add_paragraph()

    add_note_box(doc, "Quan sát cốt lõi: Không phải tất cả weights đều quan trọng như nhau. "
                      "Một tập nhỏ weight (~1%) tương ứng với activation channels có magnitude lớn "
                      "đóng vai trò quyết định chất lượng output.", "IMPORTANT")

    doc.add_paragraph("Nguyên lý AWQ — 4 bước:")
    steps_awq = [
        "Bước 1 (Calibration): Chạy forward pass trên calibration data (pileval, ~512 samples) để thu thập activation tensors.",
        "Bước 2 (Phân tích): Xác định channels nào có activation magnitude lớn (channels quan trọng ~1%).",
        "Bước 3 (Scaling): Áp dụng per-channel scaling factor s — scale lớn cho channels quan trọng, nhỏ cho channels bình thường.",
        "Bước 4 (Quantize): Quantize weights đã scale sang 4-bit, sau đó rescale khi inference.",
    ]
    for s in steps_awq:
        doc.add_paragraph(s, style='List Bullet')
    doc.add_paragraph()

    doc.add_paragraph("Công thức toán học AWQ:")
    awq_formulas = [
        "    RTN thông thường:  Q(W) = Δ · Round(W / Δ)",
        "    AWQ với scaling:   Q(s·W) / s = Δ' · Round(s·W / Δ') / s",
        "",
        "    Tối ưu hóa:  s* = argmin_s || Q(diag(s)·W) · diag(s)⁻¹ · X − W·X ||²",
        "    Trong đó X là activation tensor từ calibration data.",
    ]
    for f in awq_formulas:
        p = doc.add_paragraph()
        run = p.add_run(f)
        run.font.name = 'Consolas'
        run.font.size = Pt(10)
    doc.add_paragraph()

    # 1.4 KV Cache
    add_heading_styled(doc, "1.4. KV Cache trong Môi Trường FP16", level=2)
    doc.add_paragraph(
        "Ngoài memory cho weights, inference LLM cần KV Cache để lưu trữ Key và Value tensors "
        "cho attention mechanism. KV Cache tăng tuyến tính theo sequence length."
    )
    doc.add_paragraph()

    doc.add_paragraph("Công thức KV Cache:")
    p = doc.add_paragraph()
    run = p.add_run("    KV_per_token = 2 × num_layers × (num_kv_heads × head_dim) × precision_bytes")
    run.font.name = 'Consolas'
    run.font.size = Pt(10)
    doc.add_paragraph()

    # KV per token table
    add_styled_table(doc,
        ["Model", "Layers", "KV Heads", "Head Dim", "KV/token (FP16)"],
        [
            ["LLaMA-2-7B-32K (MHA)", "32", "32", "128", "512 KB"],
            ["LLaMA-3-8B (GQA 4:1)", "32", "8", "128", "128 KB"],
        ],
        col_widths=[5, 2.5, 2.5, 2.5, 3.5]
    )
    doc.add_paragraph()

    # KV cache at various lengths
    kv_per_token_7b = calc_kv_per_token(32, 32, 128, 2)  # LLaMA-2-7B
    add_styled_table(doc,
        ["Sequence Length", "KV Cache (FP16)", "KV Cache (INT8)"],
        [
            ["1,024 tokens", bytes_to_human(kv_per_token_7b * 1024), bytes_to_human(kv_per_token_7b // 2 * 1024)],
            ["2,048 tokens", bytes_to_human(kv_per_token_7b * 2048), bytes_to_human(kv_per_token_7b // 2 * 2048)],
            ["5,000 tokens", bytes_to_human(kv_per_token_7b * 5000), bytes_to_human(kv_per_token_7b // 2 * 5000)],
            ["8,192 tokens", bytes_to_human(kv_per_token_7b * 8192), bytes_to_human(kv_per_token_7b // 2 * 8192)],
            ["16,384 tokens", bytes_to_human(kv_per_token_7b * 16384), bytes_to_human(kv_per_token_7b // 2 * 16384)],
            ["32,768 tokens", bytes_to_human(kv_per_token_7b * 32768), bytes_to_human(kv_per_token_7b // 2 * 32768)],
        ],
        col_widths=[5, 5.5, 5.5]
    )
    doc.add_paragraph()

    add_note_box(doc, "Trong chiến lược AWQ + Unquantized KV Cache, weights được quantize 4-bit "
                      "nhưng KV cache giữ nguyên FP16 để bảo toàn chất lượng attention.", "NOTE")

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════
    # 2. TẠI SAO SỬ DỤNG AWQ
    # ════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "2. Tại Sao Sử Dụng AWQ Thay Vì Lượng Tử Hóa Thông Thường?", level=1)

    # 2.1
    add_heading_styled(doc, "2.1. Bảo Toàn Chất Lượng Output", level=2)
    doc.add_paragraph(
        "AWQ duy trì chất lượng output gần như nguyên bản so với FP16, trong khi RTN "
        "gây suy giảm đáng kể. Bảng dưới đây so sánh perplexity trên WikiText-2:"
    )
    doc.add_paragraph()

    add_styled_table(doc,
        ["Phương pháp", "Perplexity (WikiText-2)", "Suy giảm so với FP16"],
        [
            ["FP16 (baseline)", "~5.47", "—"],
            ["AWQ 4-bit", "~5.60", "+0.13 (~2.4%)"],
            ["RTN 4-bit", "~6.30", "+0.83 (~15.2%)"],
            ["GPTQ 4-bit", "~5.65", "+0.18 (~3.3%)"],
        ],
        col_widths=[5, 5.5, 5.5]
    )
    doc.add_paragraph()
    doc.add_paragraph(
        "AWQ chỉ suy giảm ~2.4% perplexity so với FP16, trong khi RTN suy giảm tới ~15.2%. "
        "Điều này có nghĩa AWQ giữ được khả năng sinh text tự nhiên và chính xác hơn nhiều."
    )

    # 2.2
    add_heading_styled(doc, "2.2. Không Cần Backpropagation", level=2)
    doc.add_paragraph(
        "AWQ chỉ cần chạy forward pass trên calibration dataset nhỏ (~512 samples), "
        "không cần gradient hay backpropagation. So sánh thời gian và yêu cầu:"
    )
    doc.add_paragraph()

    add_styled_table(doc,
        ["Phương pháp", "Cần Training?", "Calibration Data?", "Thời gian"],
        [
            ["RTN", "Không", "Không", "Vài phút"],
            ["AWQ", "Không", "Có (~512 samples)", "~1-2 giờ"],
            ["GPTQ", "Không", "Có (cần hessian)", "~2-4 giờ"],
            ["QAT", "Có (full training)", "Có (full dataset)", "Nhiều giờ/ngày"],
        ],
        col_widths=[4, 3.5, 4.5, 4]
    )
    doc.add_paragraph()

    # 2.3
    add_heading_styled(doc, "2.3. Giải Quyết Vấn Đề Outlier Channels", level=2)
    doc.add_paragraph(
        "Trong LLM, một số channels có activation magnitude cực lớn (outliers). "
        "Lượng tử hóa thông thường xử lý tất cả channels đều nhau, dẫn đến:"
    )
    items_outlier = [
        "Channel bình thường: giá trị [-1, +1] → quantize 4-bit ✓ chính xác",
        "Channel outlier: giá trị [-100, +100] → quantize 4-bit ✗ mất precision nghiêm trọng",
    ]
    for item in items_outlier:
        doc.add_paragraph(item, style='List Bullet')
    doc.add_paragraph(
        "AWQ phát hiện và bảo vệ các outlier channels bằng per-channel scaling factor, "
        "giữ precision cao cho channels quan trọng nhất mà không cần giữ nguyên FP16."
    )

    # 2.4
    add_heading_styled(doc, "2.4. Tương Thích Với Hardware Inference", level=2)
    doc.add_paragraph(
        "AWQ sử dụng GEMM kernel (General Matrix Multiply) đã được tối ưu cho NVIDIA GPU. "
        "Cấu hình trong project SqueezedAttention:"
    )
    code_lines = [
        'quant_config = {',
        '    "zero_point": True,      # Sử dụng zero point → chính xác hơn',
        '    "q_group_size": 128,     # 128 weights/group — cân bằng size/quality',
        '    "w_bit": 4,              # 4-bit quantization',
        '    "version": "GEMM"        # GEMM kernel — tối ưu cho inference',
        '}',
    ]
    for line in code_lines:
        p = doc.add_paragraph()
        run = p.add_run("    " + line)
        run.font.name = 'Consolas'
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)
    doc.add_paragraph()

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════
    # 3. ƯU ĐIỂM AWQ
    # ════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "3. Ưu Điểm của AWQ So Với Lượng Tử Hóa Thông Thường", level=1)

    add_heading_styled(doc, "3.1. Bảng So Sánh Tổng Hợp", level=2)
    add_styled_table(doc,
        ["Tiêu chí", "AWQ 4-bit", "RTN 4-bit", "FP16 (gốc)"],
        [
            ["Kích thước model", "~3.5 GB", "~3.5 GB", "~13.5 GB"],
            ["Tỷ lệ nén", "~3.9x", "~3.9x", "1x"],
            ["Perplexity", "~5.60", "~6.30", "~5.47"],
            ["Suy giảm chất lượng", "≤3%", "10-20%", "0%"],
            ["Tốc độ inference", "Nhanh hơn FP16 1.5-2x", "Nhanh hơn FP16 1.5x", "Baseline"],
            ["Hỗ trợ hardware", "NVIDIA GPU (GEMM)", "Phổ biến", "Tất cả"],
            ["Cần calibration", "Có (~512 samples)", "Không", "Không"],
            ["Thời gian quantize", "1-2 giờ", "Vài phút", "—"],
            ["KV Cache precision", "FP16", "FP16", "FP16"],
        ],
        col_widths=[4.5, 4, 3.5, 4]
    )
    doc.add_paragraph()

    add_heading_styled(doc, "3.2. Ưu Điểm Chi Tiết", level=2)

    advantages = [
        ("✓ Chất lượng gần như FP16",
         "Accuracy trên benchmarks (LongBench, MMLU) chỉ giảm 1-3%. Output coherent, không bị hallucination "
         "hay lỗi logic do quantization. Đặc biệt quan trọng với long context (32K tokens)."),
        ("✓ Giảm 75% Memory cho Weights",
         "FP16: 6.74B × 2 bytes = 13.48 GB → AWQ: 6.74B × 0.5 bytes ≈ 3.5 GB. Tiết kiệm ~10 GB (~74%)."),
        ("✓ Tăng Tốc Inference",
         "Ít bytes cần đọc từ GPU memory → giảm memory bandwidth bottleneck. "
         "Prefill nhanh hơn 1.3-1.5x, Decode nhanh hơn 1.5-2x. Kết hợp SDPA: thêm 10-30%."),
        ("✓ Kết Hợp Tốt Với KV Cache Optimizations",
         "Weights nhẹ → dành nhiều VRAM cho KV cache → output tốt hơn cho long context. "
         "KV cache FP16 unquantized + SDPA tiled attention = chiến lược tối ưu."),
        ("✓ Quy Trình Quantize Đơn Giản",
         "Chỉ cần chạy 1 script: python quantize_awq.py --model_path ... --output_path ... --w_bit 4 --q_group_size 128"),
    ]
    for title, desc in advantages:
        p = doc.add_paragraph()
        run = p.add_run(title)
        run.bold = True
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0x1F, 0x7A, 0x3D)
        p2 = doc.add_paragraph(desc)
        p2.paragraph_format.left_indent = Cm(1)
        p2.paragraph_format.space_after = Pt(8)

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════
    # 4. PHÂN TÍCH VRAM
    # ════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "4. Phân Tích VRAM Trên GPU 16GB và 8GB", level=1)

    # Constants
    LLAMA2_7B_LAYERS = 32
    LLAMA2_7B_KV_HEADS = 32
    LLAMA2_7B_HEAD_DIM = 128
    FP16_WEIGHT = 13.5  # GB
    AWQ_WEIGHT = 3.5    # GB
    RTN_WEIGHT = 3.5    # GB
    OVERHEAD = 0.7      # GB
    TOKEN_TARGET = 5000

    kv_fp16 = calc_kv_per_token(LLAMA2_7B_LAYERS, LLAMA2_7B_KV_HEADS, LLAMA2_7B_HEAD_DIM, 2)
    kv_int8 = calc_kv_per_token(LLAMA2_7B_LAYERS, LLAMA2_7B_KV_HEADS, LLAMA2_7B_HEAD_DIM, 1)

    # 4.1 Memory Budget
    add_heading_styled(doc, "4.1. Memory Budget Tổng Quan", level=2)
    doc.add_paragraph("Tổng VRAM cần thiết khi inference:")
    p = doc.add_paragraph()
    run = p.add_run("    Total VRAM = Memory_weights + Memory_KV_cache + Memory_overhead")
    run.font.name = 'Consolas'
    run.font.size = Pt(10)
    doc.add_paragraph()
    doc.add_paragraph("Trong đó:")
    items_mem = [
        f"Memory_overhead ≈ {OVERHEAD} GB (CUDA context, activations, buffers)",
        f"KV Cache per token (LLaMA-2-7B, FP16) = {bytes_to_human(kv_fp16)} ({kv_fp16:,} bytes)",
        f"KV Cache per token (LLaMA-2-7B, INT8) = {bytes_to_human(kv_int8)} ({kv_int8:,} bytes)",
    ]
    for item in items_mem:
        doc.add_paragraph(item, style='List Bullet')
    doc.add_paragraph()

    # ════════════════════════════════════════════════════════════════════
    # 4.2 SO SÁNH Ở MỨC 5,000 TOKENS
    # ════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "4.2. So Sánh Chi Tiết Ở Mức 5,000 Tokens", level=2)
    doc.add_paragraph(
        f"Phần này phân tích chi tiết tổng VRAM tiêu thụ khi xử lý {TOKEN_TARGET:,} tokens "
        f"cho cả 3 phương pháp: FP16, RTN 4-bit, và AWQ 4-bit."
    )
    doc.add_paragraph()

    # Calculate values at 5000 tokens
    kv_5000_fp16_gb = (kv_fp16 * TOKEN_TARGET) / (1024**3)
    kv_5000_int8_gb = (kv_int8 * TOKEN_TARGET) / (1024**3)

    total_fp16 = FP16_WEIGHT + OVERHEAD + kv_5000_fp16_gb
    total_rtn = RTN_WEIGHT + OVERHEAD + kv_5000_fp16_gb
    total_awq = AWQ_WEIGHT + OVERHEAD + kv_5000_fp16_gb
    total_awq_int8kv = AWQ_WEIGHT + OVERHEAD + kv_5000_int8_gb

    # Main comparison table at 5000 tokens
    p = doc.add_paragraph()
    run = p.add_run(f"Bảng 4.2a: Phân tích VRAM tại {TOKEN_TARGET:,} tokens (KV Cache FP16)")
    run.bold = True
    run.font.size = Pt(11)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_styled_table(doc,
        ["Thành phần", "FP16 (gốc)", "RTN 4-bit", "AWQ 4-bit"],
        [
            ["Weights", f"{FP16_WEIGHT:.1f} GB", f"{RTN_WEIGHT:.1f} GB", f"{AWQ_WEIGHT:.1f} GB"],
            ["Overhead (CUDA)", f"{OVERHEAD:.1f} GB", f"{OVERHEAD:.1f} GB", f"{OVERHEAD:.1f} GB"],
            [f"KV Cache ({TOKEN_TARGET:,} tokens, FP16)",
             f"{kv_5000_fp16_gb:.2f} GB", f"{kv_5000_fp16_gb:.2f} GB", f"{kv_5000_fp16_gb:.2f} GB"],
            ["TỔNG VRAM CẦN THIẾT",
             f"{total_fp16:.2f} GB", f"{total_rtn:.2f} GB", f"{total_awq:.2f} GB"],
            ["Vừa GPU 16GB?",
             "✓ Vừa" if total_fp16 <= 16 else "✗ KHÔNG",
             "✓ Vừa" if total_rtn <= 16 else "✗ KHÔNG",
             "✓ Vừa" if total_awq <= 16 else "✗ KHÔNG"],
            ["Vừa GPU 8GB?",
             "✓ Vừa" if total_fp16 <= 8 else "✗ KHÔNG",
             "✓ Vừa" if total_rtn <= 8 else "✗ KHÔNG",
             "✓ Vừa" if total_awq <= 8 else "✗ KHÔNG"],
            ["VRAM còn dư (16GB)", 
             f"{max(16 - total_fp16, 0):.2f} GB",
             f"{max(16 - total_rtn, 0):.2f} GB",
             f"{max(16 - total_awq, 0):.2f} GB"],
            ["VRAM còn dư (8GB)",
             f"{max(8 - total_fp16, 0):.2f} GB",
             f"{max(8 - total_rtn, 0):.2f} GB",
             f"{max(8 - total_awq, 0):.2f} GB"],
        ],
        col_widths=[5, 3.5, 3.5, 3.5]
    )
    doc.add_paragraph()

    # Quality comparison at 5000 tokens
    p = doc.add_paragraph()
    run = p.add_run(f"Bảng 4.2b: So sánh chất lượng tại {TOKEN_TARGET:,} tokens")
    run.bold = True
    run.font.size = Pt(11)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_styled_table(doc,
        ["Tiêu chí", "FP16 (gốc)", "RTN 4-bit", "AWQ 4-bit"],
        [
            ["Perplexity", "~5.47 (tốt nhất)", "~6.30 (kém)", "~5.60 (gần FP16)"],
            ["VRAM tổng", f"{total_fp16:.2f} GB", f"{total_rtn:.2f} GB", f"{total_awq:.2f} GB"],
            ["Tiết kiệm VRAM vs FP16", "—", f"{total_fp16 - total_rtn:.1f} GB ({(1-total_rtn/total_fp16)*100:.0f}%)",
             f"{total_fp16 - total_awq:.1f} GB ({(1-total_awq/total_fp16)*100:.0f}%)"],
            ["Chạy được trên 16GB?",
             "✓" if total_fp16 <= 16 else "✗",
             "✓" if total_rtn <= 16 else "✗",
             "✓" if total_awq <= 16 else "✗"],
            ["Chạy được trên 8GB?",
             "✓" if total_fp16 <= 8 else "✗",
             "✓" if total_rtn <= 8 else "✗",
             "✓" if total_awq <= 8 else "✗"],
            ["Inference speed (vs FP16)", "1x (baseline)", "~1.5x", "~1.5-2x"],
            ["Chất lượng long context", "Tốt nhất", "Kém (lỗi tích lũy)", "Tốt (gần FP16)"],
        ],
        col_widths=[5, 3.5, 3.5, 3.5]
    )
    doc.add_paragraph()

    # Analysis text
    add_note_box(doc,
        f"Tại {TOKEN_TARGET:,} tokens:\n"
        f"• FP16 cần {total_fp16:.2f} GB → {'Vừa 16GB nhưng gần hết' if total_fp16 <= 16 else 'KHÔNG vừa 16GB'}, {'KHÔNG vừa 8GB' if total_fp16 > 8 else 'Vừa 8GB'}\n"
        f"• RTN 4-bit cần {total_rtn:.2f} GB → cùng VRAM với AWQ nhưng chất lượng kém hơn đáng kể\n"
        f"• AWQ 4-bit cần {total_awq:.2f} GB → tiết kiệm {total_fp16 - total_awq:.1f} GB so với FP16, chất lượng gần như giữ nguyên",
        "IMPORTANT"
    )

    # Additional: What if AWQ + INT8 KV at 5000 tokens?
    p = doc.add_paragraph()
    run = p.add_run(f"Bảng 4.2c: AWQ 4-bit + INT8 KV Cache tại {TOKEN_TARGET:,} tokens")
    run.bold = True
    run.font.size = Pt(11)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_styled_table(doc,
        ["Cấu hình", "Weights", "KV Cache", "Overhead", "Tổng VRAM", "Vừa 8GB?"],
        [
            [f"FP16 + FP16 KV", f"{FP16_WEIGHT} GB", f"{kv_5000_fp16_gb:.2f} GB", f"{OVERHEAD} GB",
             f"{total_fp16:.2f} GB", "✗" if total_fp16 > 8 else "✓"],
            [f"AWQ + FP16 KV", f"{AWQ_WEIGHT} GB", f"{kv_5000_fp16_gb:.2f} GB", f"{OVERHEAD} GB",
             f"{total_awq:.2f} GB", "✗" if total_awq > 8 else "✓"],
            [f"AWQ + INT8 KV", f"{AWQ_WEIGHT} GB", f"{kv_5000_int8_gb:.2f} GB", f"{OVERHEAD} GB",
             f"{total_awq_int8kv:.2f} GB", "✗" if total_awq_int8kv > 8 else "✓"],
        ],
        col_widths=[3.5, 2.5, 3, 2.5, 2.5, 2]
    )
    doc.add_paragraph()

    doc.add_page_break()

    # ─── 4.3 GPU 16GB ───
    add_heading_styled(doc, "4.3. GPU 16GB VRAM — Token Limits", level=2)
    doc.add_paragraph("Ví dụ GPU: NVIDIA T4, RTX 4060 Ti 16GB, A4000, Quadro P5000 16GB")
    doc.add_paragraph()

    max_fp16_16gb = calc_max_tokens(16, FP16_WEIGHT, OVERHEAD, kv_fp16)
    max_rtn_16gb = calc_max_tokens(16, RTN_WEIGHT, OVERHEAD, kv_fp16)
    max_awq_fp16kv_16gb = calc_max_tokens(16, AWQ_WEIGHT, OVERHEAD, kv_fp16)
    max_awq_int8kv_16gb = calc_max_tokens(16, AWQ_WEIGHT, OVERHEAD, kv_int8)

    add_styled_table(doc,
        ["Phương pháp", "Weight Mem", "VRAM cho KV", "Max Tokens (FP16 KV)", "Max Tokens (INT8 KV)"],
        [
            ["FP16 (gốc)", f"{FP16_WEIGHT} GB", f"{max(16-FP16_WEIGHT-OVERHEAD, 0):.1f} GB",
             f"~{max_fp16_16gb:,}", f"~{calc_max_tokens(16, FP16_WEIGHT, OVERHEAD, kv_int8):,}"],
            ["RTN 4-bit", f"{RTN_WEIGHT} GB", f"{max(16-RTN_WEIGHT-OVERHEAD, 0):.1f} GB",
             f"~{max_rtn_16gb:,}", f"~{calc_max_tokens(16, RTN_WEIGHT, OVERHEAD, kv_int8):,}"],
            ["AWQ 4-bit", f"{AWQ_WEIGHT} GB", f"{max(16-AWQ_WEIGHT-OVERHEAD, 0):.1f} GB",
             f"~{max_awq_fp16kv_16gb:,}", f"~{max_awq_int8kv_16gb:,}"],
        ],
        col_widths=[3, 2.5, 3, 3.5, 3.5]
    )
    doc.add_paragraph()

    add_note_box(doc,
        f"AWQ trên 16GB VRAM: xử lý tới ~{max_awq_fp16kv_16gb:,} tokens (FP16 KV) hoặc "
        f"~{max_awq_int8kv_16gb:,} tokens (INT8 KV) — tăng "
        f"~{max_awq_fp16kv_16gb / max(max_fp16_16gb, 1):.1f}x so với FP16 gốc!", "TIP")

    # ─── 4.4 GPU 8GB ───
    add_heading_styled(doc, "4.4. GPU 8GB VRAM — Token Limits", level=2)
    doc.add_paragraph("Ví dụ GPU: RTX 3060 8GB, RTX 4060, RTX 3070 LHR")
    doc.add_paragraph()

    max_fp16_8gb = calc_max_tokens(8, FP16_WEIGHT, OVERHEAD, kv_fp16)
    max_rtn_8gb = calc_max_tokens(8, RTN_WEIGHT, OVERHEAD, kv_fp16)
    max_awq_fp16kv_8gb = calc_max_tokens(8, AWQ_WEIGHT, OVERHEAD, kv_fp16)
    max_awq_int8kv_8gb = calc_max_tokens(8, AWQ_WEIGHT, OVERHEAD, kv_int8)

    add_styled_table(doc,
        ["Phương pháp", "Weight Mem", "VRAM cho KV", "Max Tokens (FP16 KV)", "Max Tokens (INT8 KV)"],
        [
            ["FP16 (gốc)", f"{FP16_WEIGHT} GB", "❌ Không đủ",
             f"{'❌ Không thể' if max_fp16_8gb <= 0 else f'~{max_fp16_8gb:,}'}",
             f"{'❌ Không thể' if max_fp16_8gb <= 0 else f'~{calc_max_tokens(8, FP16_WEIGHT, OVERHEAD, kv_int8):,}'}"],
            ["RTN 4-bit", f"{RTN_WEIGHT} GB", f"{max(8-RTN_WEIGHT-OVERHEAD, 0):.1f} GB",
             f"~{max_rtn_8gb:,}", f"~{calc_max_tokens(8, RTN_WEIGHT, OVERHEAD, kv_int8):,}"],
            ["AWQ 4-bit", f"{AWQ_WEIGHT} GB", f"{max(8-AWQ_WEIGHT-OVERHEAD, 0):.1f} GB",
             f"~{max_awq_fp16kv_8gb:,}", f"~{max_awq_int8kv_8gb:,}"],
        ],
        col_widths=[3, 2.5, 3, 3.5, 3.5]
    )
    doc.add_paragraph()

    add_note_box(doc,
        "FP16 KHÔNG THỂ chạy trên GPU 8GB — model weights đã chiếm 13.5 GB, vượt quá tổng VRAM. "
        "AWQ là giải pháp duy nhất khả thi, cho phép xử lý "
        f"~{max_awq_fp16kv_8gb:,} tokens (FP16 KV) hoặc ~{max_awq_int8kv_8gb:,} tokens (INT8 KV).", "WARNING")

    # ─── 4.5 Bảng Tổng Hợp ───
    add_heading_styled(doc, "4.5. Bảng Tổng Hợp: Token Limits và Tăng Giới Hạn", level=2)

    add_styled_table(doc,
        ["GPU", "Phương pháp", "Weight", "KV Budget", "Max Tokens\n(FP16 KV)", "Max Tokens\n(INT8 KV)", "Khả thi?"],
        [
            ["16 GB", "FP16 (gốc)", "13.5 GB", "1.8 GB", f"~{max_fp16_16gb:,}", 
             f"~{calc_max_tokens(16, FP16_WEIGHT, OVERHEAD, kv_int8):,}", "⚠ Hạn chế"],
            ["16 GB", "RTN 4-bit", "3.5 GB", "11.8 GB", f"~{max_rtn_16gb:,}",
             f"~{calc_max_tokens(16, RTN_WEIGHT, OVERHEAD, kv_int8):,}", "⚠ Chất lượng kém"],
            ["16 GB", "AWQ 4-bit", "3.5 GB", "11.8 GB", f"~{max_awq_fp16kv_16gb:,}",
             f"~{max_awq_int8kv_16gb:,}", "✓ Tối ưu"],
            ["8 GB", "FP16 (gốc)", "13.5 GB", "—", "❌", "❌", "❌ Không thể"],
            ["8 GB", "RTN 4-bit", "3.5 GB", "3.8 GB", f"~{max_rtn_8gb:,}",
             f"~{calc_max_tokens(8, RTN_WEIGHT, OVERHEAD, kv_int8):,}", "⚠ Chất lượng kém"],
            ["8 GB", "AWQ 4-bit", "3.5 GB", "3.8 GB", f"~{max_awq_fp16kv_8gb:,}",
             f"~{max_awq_int8kv_8gb:,}", "✓ Tối ưu"],
        ],
        col_widths=[2, 2.5, 2, 2, 2.5, 2.5, 2.5]
    )
    doc.add_paragraph()

    # Tăng giới hạn token summary
    p = doc.add_paragraph()
    run = p.add_run("So sánh tăng giới hạn token:")
    run.bold = True
    run.font.size = Pt(11)

    add_styled_table(doc,
        ["GPU VRAM", "FP16 → AWQ (FP16 KV)", "FP16 → AWQ (INT8 KV)"],
        [
            ["16 GB",
             f"{max_fp16_16gb:,} → {max_awq_fp16kv_16gb:,} (+{max_awq_fp16kv_16gb/max(max_fp16_16gb,1):.1f}x)",
             f"{max_fp16_16gb:,} → {max_awq_int8kv_16gb:,} (+{max_awq_int8kv_16gb/max(max_fp16_16gb,1):.1f}x)"],
            ["8 GB",
             f"❌ → {max_awq_fp16kv_8gb:,} (từ bất khả thi → khả thi)",
             f"❌ → {max_awq_int8kv_8gb:,} (từ bất khả thi → khả thi)"],
        ],
        col_widths=[3, 6.5, 6.5]
    )
    doc.add_paragraph()

    doc.add_page_break()

    # ════════════════════════════════════════════════════════════════════
    # 5. KẾT LUẬN
    # ════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, "5. Kết Luận và Khuyến Nghị", level=1)

    add_heading_styled(doc, "5.1. Kết Luận", level=2)
    conclusions = [
        f"AWQ giảm ~75% memory cho weights (13.5 GB → 3.5 GB) với ≤3% suy giảm chất lượng.",
        f"So với RTN thông thường, AWQ có cùng tỷ lệ nén nhưng chất lượng tốt hơn đáng kể (~5.60 vs ~6.30 perplexity).",
        f"Tại {TOKEN_TARGET:,} tokens: FP16 cần {total_fp16:.2f} GB, AWQ chỉ cần {total_awq:.2f} GB — tiết kiệm {total_fp16 - total_awq:.1f} GB.",
        f"Trên GPU 16GB, AWQ tăng giới hạn token từ ~{max_fp16_16gb:,} lên ~{max_awq_fp16kv_16gb:,} (FP16 KV) hoặc ~{max_awq_int8kv_16gb:,} (INT8 KV).",
        f"Trên GPU 8GB, AWQ là giải pháp duy nhất khả thi, hỗ trợ ~{max_awq_fp16kv_8gb:,}-{max_awq_int8kv_8gb:,} tokens.",
        "Kết hợp AWQ + FP16 KV cache + SDPA (trong project SqueezedAttention) là chiến lược tối ưu nhất.",
    ]
    for i, c in enumerate(conclusions, 1):
        p = doc.add_paragraph(f"{i}. {c}")
        p.paragraph_format.space_after = Pt(4)

    add_heading_styled(doc, "5.2. Khuyến Nghị Thực Tiễn", level=2)
    add_styled_table(doc,
        ["GPU", "Khuyến nghị"],
        [
            ["16 GB VRAM", "Sử dụng AWQ 4-bit + FP16 KV cache + SDPA. "
                           "Đủ cho hầu hết use cases long-context (≤23K tokens). "
                           "Nếu cần >23K tokens, chuyển KV cache sang INT8."],
            ["8 GB VRAM", "Bắt buộc dùng AWQ 4-bit. Kết hợp INT8 KV cache nếu cần >7.6K tokens. "
                          "Cân nhắc GQA models (như LLaMA-3) để giảm thêm KV cache."],
            ["Batch inference", "AWQ cho phép tăng batch size nhờ tiết kiệm weight memory — "
                                "hữu ích cho serving nhiều requests đồng thời."],
        ],
        col_widths=[3.5, 12.5]
    )
    doc.add_paragraph()

    # ─── Phụ Lục ───
    add_heading_styled(doc, "Phụ Lục: Tham Khảo", level=1)
    refs = [
        "Lin et al., \"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration\", MLSys 2024.",
        "AutoAWQ: https://github.com/casper-hansen/AutoAWQ",
        "Coleman et al., \"Squeezed Attention: Accelerating Long Context Length LLM Inference\", 2024.",
    ]
    for i, ref in enumerate(refs, 1):
        doc.add_paragraph(f"[{i}] {ref}")

    # ─── Save ───
    output_path = os.path.join(os.path.dirname(__file__), "BaoCao_AWQ_vs_LuongTuHoa.docx")
    doc.save(output_path)
    print(f"\n[DONE] Da tao bao cao Word tai: {output_path}")
    print(f"   Kich thuoc: {os.path.getsize(output_path) / 1024:.1f} KB")
    return output_path


if __name__ == "__main__":
    main()
