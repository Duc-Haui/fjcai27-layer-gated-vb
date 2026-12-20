"""
vLLM OpenAI-Compatible Server Launcher.

Khởi động vLLM serving API cho LLM inference với KV cache management tối ưu.

vLLM tự động quản lý:
- PagedAttention (KV cache paging)
- Continuous batching
- GPU memory utilization
- Prefix caching (cho repeated prefixes)

Cách chạy:
    python serve_vllm.py --model /home/mtahackathon/models/LLaMA-2-7B-32K
    python serve_vllm.py --model /home/mtahackathon/models/LLaMA-2-7B-32K --gpu-memory-utilization 0.85
    python serve_vllm.py --model TheBloke/Meta-Llama-3-8B-Instruct-AWQ --quantization awq

Sau khi chạy, test bằng curl:
    curl http://localhost:8000/v1/completions \\
        -H "Content-Type: application/json" \\
        -d '{"model": "LLaMA-2-7B-32K", "prompt": "Hello", "max_tokens": 50}'
"""

import argparse
import os
import subprocess
import sys


def check_vllm_installed():
    """Kiểm tra vLLM đã cài đặt chưa."""
    try:
        import vllm
        print(f"  ✅ vLLM version: {vllm.__version__}")
        return True
    except ImportError:
        print("  ❌ vLLM chưa được cài đặt.")
        print("  ➡️  Cài đặt: pip install vllm")
        return False


def build_vllm_command(args):
    """Tạo command line cho vLLM server."""
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model,
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--host", args.host,
        "--port", str(args.port),
        "--max-model-len", str(args.max_model_len),
    ]
    
    if args.quantization:
        cmd.extend(["--quantization", args.quantization])
    
    if args.dtype:
        cmd.extend(["--dtype", args.dtype])
    
    if args.tensor_parallel_size > 1:
        cmd.extend(["--tensor-parallel-size", str(args.tensor_parallel_size)])
    
    if args.enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    
    return cmd


def print_usage_examples(args):
    """In ví dụ sử dụng API."""
    model_name = os.path.basename(args.model)
    base_url = f"http://{args.host}:{args.port}"
    
    print(f"""
{'=' * 70}
  vLLM SERVER READY
  Endpoint: {base_url}
  Model:    {args.model}
{'=' * 70}

  ┌─── Ví dụ sử dụng ──────────────────────────────────────────────┐
  │                                                                  │
  │ 1. Completions API:                                              │
  │    curl {base_url}/v1/completions \\                 │
  │      -H "Content-Type: application/json" \\                      │
  │      -d '{{"model": "{model_name}",                     │
  │           "prompt": "What is attention?",                        │
  │           "max_tokens": 100}}'                                   │
  │                                                                  │
  │ 2. Chat API:                                                     │
  │    curl {base_url}/v1/chat/completions \\             │
  │      -H "Content-Type: application/json" \\                      │
  │      -d '{{"model": "{model_name}",                     │
  │           "messages": [{{"role": "user",                         │
  │              "content": "Explain KV cache"}}]}}'                 │
  │                                                                  │
  │ 3. Python client (openai SDK):                                   │
  │    from openai import OpenAI                                     │
  │    client = OpenAI(base_url="{base_url}/v1",         │
  │                    api_key="dummy")                              │
  │    resp = client.completions.create(                             │
  │        model="{model_name}",                            │
  │        prompt="Hello", max_tokens=50)                            │
  │                                                                  │
  │ 4. Health check:                                                 │
  │    curl {base_url}/health                            │
  │                                                                  │
  └──────────────────────────────────────────────────────────────────┘
""")


def main():
    parser = argparse.ArgumentParser(
        description="vLLM OpenAI-Compatible Server Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python serve_vllm.py --model /home/mtahackathon/models/LLaMA-2-7B-32K
  python serve_vllm.py --model TheBloke/Meta-Llama-3-8B-Instruct-AWQ --quantization awq
  python serve_vllm.py --model /home/mtahackathon/models/LLaMA-2-7B-32K --enable-prefix-caching
        """
    )
    
    parser.add_argument("--model", type=str, required=True,
                        help="Đường dẫn model (local hoặc HuggingFace)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85,
                        help="Tỷ lệ VRAM sử dụng (0.0-1.0). Mặc định: 0.85")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=4096,
                        help="Max context length. LLaMA-2-7B-32K hỗ trợ tới 32768 nhưng 16GB VRAM chỉ nên dùng 4096-8192")
    parser.add_argument("--quantization", type=str, default=None,
                        choices=["awq", "gptq", "squeezellm", "fp8", None],
                        help="Quantization method")
    parser.add_argument("--dtype", type=str, default=None,
                        choices=["float16", "bfloat16", "float32", None])
    parser.add_argument("--tensor-parallel-size", type=int, default=1,
                        help="Số GPU cho tensor parallelism")
    parser.add_argument("--enable-prefix-caching", action="store_true",
                        help="Bật prefix caching (tốt cho fixed-context apps)")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Trust remote code cho custom models")
    parser.add_argument("--dry-run", action="store_true",
                        help="Chỉ in command, không chạy")
    
    args = parser.parse_args()
    
    print(f"\n{'=' * 70}")
    print(f"  vLLM Server Launcher")
    print(f"{'=' * 70}")
    
    # Check vLLM
    if not check_vllm_installed():
        print("\n  Hướng dẫn cài đặt:")
        print("    pip install vllm")
        print("    # Hoặc cho CUDA 12.1:")
        print("    pip install vllm --extra-index-url https://download.pytorch.org/whl/cu121")
        sys.exit(1)
    
    # Build command
    cmd = build_vllm_command(args)
    cmd_str = " ".join(cmd)
    
    print(f"\n  Command: {cmd_str}")
    
    if args.dry_run:
        print("\n  [DRY RUN] Không chạy server.")
        print_usage_examples(args)
        return
    
    print(f"\n  🚀 Đang khởi động vLLM server...")
    print(f"  ⏳ Lần đầu sẽ mất vài phút để load model...")
    
    # Print usage before starting (vì server sẽ block)
    print_usage_examples(args)
    
    try:
        process = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
        process.wait()
    except KeyboardInterrupt:
        print("\n\n  ⛔ Server đã dừng (Ctrl+C)")
        process.terminate()


if __name__ == "__main__":
    main()
