"""
KV Cache Size Calculator.

Công thức tính kích thước KV cache mỗi token (bytes):
    KV_bytes_per_token = 2 * num_layers * (num_kv_heads * head_dim) * precision_in_bytes

Trong đó:
    - 2: cho cả Key và Value
    - num_layers: số transformer layers
    - num_kv_heads: số KV heads (= num_attention_heads nếu MHA, < num_attention_heads nếu GQA/MQA)
    - head_dim: kích thước mỗi head (thường = hidden_size / num_attention_heads)
    - precision_in_bytes: 2 cho FP16/BF16, 4 cho FP32, 1 cho INT8

Cách chạy:
    python kv_cache_calculator.py --model /home/mtahackathon/models/LLaMA-2-7B-32K
    python kv_cache_calculator.py --model meta-llama/Llama-2-7b-hf --seq_lengths 1024 4096 16384 32768
    python kv_cache_calculator.py --num_layers 32 --num_heads 32 --head_dim 128 --seq_lengths 1024 8192
"""

import argparse
import json
import os
import sys


def calc_kv_cache_per_token(num_layers, num_kv_heads, head_dim, precision_bytes=2):
    """
    Tính kích thước KV cache cho MỘT token (bytes).
    
    Công thức: 2 * num_layers * (num_kv_heads * head_dim) * precision_bytes
    
    Args:
        num_layers: Số transformer layers
        num_kv_heads: Số KV heads (GQA dùng ít hơn attention heads)
        head_dim: Kích thước mỗi attention head
        precision_bytes: Số bytes cho mỗi phần tử (2=FP16, 4=FP32, 1=INT8)
    
    Returns:
        Kích thước KV cache per token (bytes)
    """
    return 2 * num_layers * (num_kv_heads * head_dim) * precision_bytes


def calc_kv_cache_total(num_layers, num_kv_heads, head_dim, seq_length, precision_bytes=2):
    """Tính tổng KV cache cho một sequence (bytes)."""
    return calc_kv_cache_per_token(num_layers, num_kv_heads, head_dim, precision_bytes) * seq_length


def bytes_to_human(size_bytes):
    """Chuyển bytes thành định dạng dễ đọc."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.2f} KB"
    elif size_bytes < 1024 ** 3:
        return f"{size_bytes / (1024 ** 2):.2f} MB"
    else:
        return f"{size_bytes / (1024 ** 3):.2f} GB"


def load_model_config(model_path):
    """
    Tự động đọc config từ HuggingFace model (local hoặc hub).
    
    Returns:
        dict với các key: num_layers, num_attention_heads, num_kv_heads, head_dim, hidden_size, model_type
    """
    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    except ImportError:
        # Fallback: đọc trực tiếp config.json
        config_path = os.path.join(model_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                raw = json.load(f)
            
            class SimpleConfig:
                pass
            
            config = SimpleConfig()
            for k, v in raw.items():
                setattr(config, k, v)
        else:
            raise FileNotFoundError(
                f"Không tìm thấy config tại {model_path}. "
                "Cài transformers hoặc chỉ đường dẫn chứa config.json."
            )
    
    # Trích xuất các tham số
    num_layers = getattr(config, 'num_hidden_layers', None)
    num_attention_heads = getattr(config, 'num_attention_heads', None)
    hidden_size = getattr(config, 'hidden_size', None)
    model_type = getattr(config, 'model_type', 'unknown')
    
    # GQA: num_key_value_heads (Llama-2 dùng MHA nên = num_attention_heads)
    num_kv_heads = getattr(config, 'num_key_value_heads', num_attention_heads)
    
    # Head dim
    head_dim = getattr(config, 'head_dim', None)
    if head_dim is None and hidden_size and num_attention_heads:
        head_dim = hidden_size // num_attention_heads
    
    return {
        'num_layers': num_layers,
        'num_attention_heads': num_attention_heads,
        'num_kv_heads': num_kv_heads,
        'head_dim': head_dim,
        'hidden_size': hidden_size,
        'model_type': model_type,
    }


def print_model_info(info, model_name=""):
    """In thông tin model."""
    print(f"\n{'=' * 70}")
    print(f"  MODEL: {model_name}")
    print(f"{'=' * 70}")
    print(f"  Model type:          {info['model_type']}")
    print(f"  Hidden size:         {info['hidden_size']}")
    print(f"  Num layers:          {info['num_layers']}")
    print(f"  Num attention heads: {info['num_attention_heads']}")
    print(f"  Num KV heads:        {info['num_kv_heads']}", end="")
    
    if info['num_kv_heads'] == info['num_attention_heads']:
        print("  (MHA — Multi-Head Attention)")
    elif info['num_kv_heads'] == 1:
        print("  (MQA — Multi-Query Attention)")
    else:
        ratio = info['num_attention_heads'] // info['num_kv_heads']
        print(f"  (GQA — Grouped-Query, ratio={ratio}:1)")
    
    print(f"  Head dim:            {info['head_dim']}")
    
    # GQA savings
    if info['num_kv_heads'] < info['num_attention_heads']:
        savings = (1 - info['num_kv_heads'] / info['num_attention_heads']) * 100
        print(f"  GQA KV savings:      {savings:.1f}% so với MHA")


def print_kv_table(info, seq_lengths, precisions):
    """In bảng kích thước KV cache."""
    num_layers = info['num_layers']
    num_kv_heads = info['num_kv_heads']
    head_dim = info['head_dim']
    
    # Per-token
    print(f"\n{'─' * 70}")
    print(f"  KV CACHE SIZE PER TOKEN")
    print(f"  Formula: 2 × {num_layers} layers × ({num_kv_heads} KV heads × {head_dim} dim) × precision")
    print(f"{'─' * 70}")
    
    prec_names = {1: "INT8", 2: "FP16/BF16", 4: "FP32"}
    
    header = f"  {'Precision':<12}"
    header += f"{'Per Token':>15}"
    print(header)
    print(f"  {'─' * 30}")
    
    for p in precisions:
        per_token = calc_kv_cache_per_token(num_layers, num_kv_heads, head_dim, p)
        print(f"  {prec_names.get(p, f'{p}B'):<12}{bytes_to_human(per_token):>15}")
    
    # Total table
    print(f"\n{'─' * 70}")
    print(f"  TOTAL KV CACHE SIZE (FP16/BF16)")
    print(f"{'─' * 70}")
    
    header = f"  {'Seq Length':>12}"
    header += f"{'Total KV Cache':>18}"
    header += f"{'% of 16GB VRAM':>18}"
    print(header)
    print(f"  {'─' * 48}")
    
    for seq_len in seq_lengths:
        total = calc_kv_cache_total(num_layers, num_kv_heads, head_dim, seq_len, precision_bytes=2)
        pct_16gb = total / (16 * 1024 ** 3) * 100
        print(f"  {seq_len:>12,}{bytes_to_human(total):>18}{pct_16gb:>17.2f}%")
    
    # Multi-precision comparison
    print(f"\n{'─' * 70}")
    print(f"  SO SÁNH PRECISION (seq_length={seq_lengths[-1]:,})")
    print(f"{'─' * 70}")
    
    header = f"  {'Precision':<12}{'Total Cache':>15}{'Savings vs FP32':>18}"
    print(header)
    print(f"  {'─' * 45}")
    
    fp32_total = calc_kv_cache_total(num_layers, num_kv_heads, head_dim, seq_lengths[-1], 4)
    for p in precisions:
        total = calc_kv_cache_total(num_layers, num_kv_heads, head_dim, seq_lengths[-1], p)
        savings = (1 - total / fp32_total) * 100
        savings_str = f"{savings:.0f}%" if p != 4 else "—"
        print(f"  {prec_names.get(p, f'{p}B'):<12}{bytes_to_human(total):>15}{savings_str:>18}")
    
    print(f"{'─' * 70}")


def main():
    parser = argparse.ArgumentParser(
        description="KV Cache Size Calculator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python kv_cache_calculator.py --model /home/mtahackathon/models/LLaMA-2-7B-32K
  python kv_cache_calculator.py --model TheBloke/Meta-Llama-3-8B-Instruct-AWQ
  python kv_cache_calculator.py --num_layers 32 --num_heads 32 --head_dim 128
        """
    )
    
    # Model-based config
    parser.add_argument("--model", type=str, default=None,
                        help="Đường dẫn model (local hoặc HuggingFace hub ID)")
    
    # Manual config (khi không có model)
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--num_heads", type=int, default=None,
                        help="Số attention heads (= num_kv_heads nếu MHA)")
    parser.add_argument("--num_kv_heads", type=int, default=None,
                        help="Số KV heads (cho GQA/MQA). Mặc định = num_heads")
    parser.add_argument("--head_dim", type=int, default=None)
    parser.add_argument("--hidden_size", type=int, default=None,
                        help="Hidden size (dùng để tính head_dim nếu không chỉ định)")
    
    # Sequence lengths
    parser.add_argument("--seq_lengths", type=int, nargs="+",
                        default=[1024, 4096, 8192, 16384, 32768],
                        help="Danh sách sequence lengths để tính")
    
    # Output
    parser.add_argument("--json", action="store_true",
                        help="Xuất kết quả dạng JSON")
    
    args = parser.parse_args()
    
    # Lấy config
    if args.model:
        info = load_model_config(args.model)
        model_name = args.model
    elif args.num_layers and args.num_heads:
        head_dim = args.head_dim
        if head_dim is None and args.hidden_size:
            head_dim = args.hidden_size // args.num_heads
        elif head_dim is None:
            head_dim = 128  # Default
        
        num_kv_heads = args.num_kv_heads if args.num_kv_heads else args.num_heads
        
        info = {
            'num_layers': args.num_layers,
            'num_attention_heads': args.num_heads,
            'num_kv_heads': num_kv_heads,
            'head_dim': head_dim,
            'hidden_size': args.num_heads * head_dim,
            'model_type': 'manual',
        }
        model_name = f"Manual ({args.num_layers}L, {args.num_heads}H, {head_dim}D)"
    else:
        parser.error("Phải chỉ định --model hoặc --num_layers + --num_heads")
        return
    
    # Validate
    required = ['num_layers', 'num_kv_heads', 'head_dim']
    for key in required:
        if info.get(key) is None:
            print(f"[ERROR] Thiếu thông tin: {key}")
            return
    
    precisions = [1, 2, 4]  # INT8, FP16, FP32
    
    if args.json:
        result = {
            "model": model_name,
            "config": info,
            "per_token_bytes": {},
            "total_bytes": {},
        }
        prec_names = {1: "int8", 2: "fp16", 4: "fp32"}
        for p in precisions:
            pname = prec_names[p]
            result["per_token_bytes"][pname] = calc_kv_cache_per_token(
                info['num_layers'], info['num_kv_heads'], info['head_dim'], p
            )
            result["total_bytes"][pname] = {}
            for sl in args.seq_lengths:
                result["total_bytes"][pname][str(sl)] = calc_kv_cache_total(
                    info['num_layers'], info['num_kv_heads'], info['head_dim'], sl, p
                )
        print(json.dumps(result, indent=2))
    else:
        print_model_info(info, model_name)
        print_kv_table(info, args.seq_lengths, precisions)


if __name__ == "__main__":
    main()
