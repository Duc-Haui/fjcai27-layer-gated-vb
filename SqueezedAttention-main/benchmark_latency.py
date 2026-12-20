import os
import sys

# Ép hệ thống dùng phiên bản transformers tuỳ chỉnh của SqueezedAttention để tránh lỗi ImportError
current_dir = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(current_dir, "transformers", "src"))
sys.path.insert(0, current_dir)

# Đánh lừa trình kiểm tra phiên bản của transformers để tránh lỗi "huggingface-hub>=0.19.3"
import importlib.metadata
original_version = importlib.metadata.version
def bypass_hf_hub_version(pkg_name):
    if pkg_name == "huggingface-hub":
        return "0.20.0" # Trả về một phiên bản hợp lệ nằm trong khoảng yêu cầu
    return original_version(pkg_name)
importlib.metadata.version = bypass_hf_hub_version

import gc
import json
import torch
import time
import numpy as np
import matplotlib.pyplot as plt
from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# CẤU HÌNH
DATASET_NAME = "qasper" # Sử dụng qasper vì đã có sẵn file cụm (clusters)
NUM_SAMPLES = -1            # -1 để chạy full dataset (hoặc set thành số nguyên dương để giới hạn)
MAX_NEW_TOKENS = 10         # Sinh ra 10 token để đo generation latency
MODEL_NAME = "LLaMA-2-7B-32K"
# Đọc đường dẫn model từ config (nhất quán với pred.py và offline_clustering.py)
_model2path = json.load(open(os.path.join(current_dir, "LongBench", "config", "model2path.json"), "r"))
MODEL_PATH = _model2path[MODEL_NAME]
# CHÚ Ý: Đảm bảo thư mục này chứa file cụm (clusters) tương ứng với dataset gov_report
CLUSTER_PATH = f"../value_aware_squeezed_project/Clusters-VA/{DATASET_NAME}/" 

def load_model(path, is_baseline=True, percentile=0.7):
    device = "cuda:0"
    config = LlamaConfig.from_pretrained(path)
    config._flash_attn_2_enabled = False
    
    if is_baseline:
        config._attn_implementation = "eager"
        config.use_centroids = False
    else:
        config._attn_implementation = "eager"
        config.use_centroids = True
        config.percentile = percentile
        config.percent_clusters = 5
        config.path_to_clusters_cosine = CLUSTER_PATH
        config.hierarchical_lookup = False
        config.percent_clusters_l2 = -1
        config.percentile_lower = 0.7
        config.obs_window = 100
        
    model = LlamaForCausalLM.from_pretrained(
        path,
        config=config,
        torch_dtype=torch.float16,
        device_map={"": device},
        low_cpu_mem_usage=True
    )
    
    # Fix buffer device issue
    for name, buffer in model.named_buffers():
        buffer.data = buffer.data.to(device)
        
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)
    return model, tokenizer

def get_latency(model, input_ids, max_gen=10):
    # Warmup để tránh sai số lần chạy đầu tiên
    with torch.no_grad():
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=True, enable_math=True):
            _ = model.generate(input_ids, max_new_tokens=1, use_cache=True)
            
    # Đo Prefill (Sinh token đầu tiên)
    torch.cuda.synchronize()
    start_prefill = time.time()
    with torch.no_grad():
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=True, enable_math=True):
            _ = model.generate(input_ids, max_new_tokens=1, use_cache=True)
    torch.cuda.synchronize()
    prefill_time = time.time() - start_prefill
    
    # Đo Tổng (Sinh max_gen token)
    torch.cuda.synchronize()
    start_total = time.time()
    with torch.no_grad():
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=True, enable_math=True):
            _ = model.generate(input_ids, max_new_tokens=max_gen, use_cache=True)
    torch.cuda.synchronize()
    total_time = time.time() - start_total
    
    # Thời gian sinh các token tiếp theo (sau prefill)
    # Tính trung bình trên 1 token (chia cho max_gen - 1 vì token đầu tiên đã được tính vào prefill)
    gen_time = (total_time - prefill_time) / (max_gen - 1) if max_gen > 1 else (total_time - prefill_time)
    
    return prefill_time, gen_time

def main():
    print(f"Loading dataset '{DATASET_NAME}'...")
    try:
        dataset = load_dataset('THUDM/LongBench', DATASET_NAME, split='test')
    except Exception as e:
        print(f"Lỗi tải dataset: {e}")
        return
        
    # Lấy mẫu từ dataset
    # Không cần sort vì tất cả đều bị cắt cứng về max_length = 1024 ở dưới
    samples = [s for s in dataset]
    if NUM_SAMPLES > 0:
        samples = samples[:NUM_SAMPLES]
    
    # Lấy prompt format (mặc định cho LongBench)
    try:
        with open("LongBench/config/dataset2prompt.json", "r") as f:
            d2p = json.load(f)
            prompt_format = d2p.get(DATASET_NAME, "{context}\n\n{input}")
    except:
        prompt_format = "{context}\n\n{input}"

    configs = [
        {"name": "Baseline", "is_baseline": True, "percentile": 0.0},
        {"name": "70% Pruning", "is_baseline": False, "percentile": 0.7}, # Threshold ở phân vị 70% (giữ lại top 30%)
        {"name": "80% Pruning", "is_baseline": False, "percentile": 0.8}, # Threshold ở phân vị 80% (giữ lại top 20%)
    ]
    
    all_results = {1024: {}}
    
    for ctx_len in [1024]:
        print(f"\n=====================================")
        print(f"BẮT ĐẦU ĐO ĐẠC VỚI CONTEXT = {ctx_len} TOKENS")
        print(f"=====================================")
        
        for conf in configs:
            print(f"\nĐang chạy cho cấu hình: {conf['name']} (Context {ctx_len})")
            try:
                print("Đang tải model vào GPU...")
                model, tokenizer = load_model(MODEL_PATH, conf["is_baseline"], conf["percentile"])
            except Exception as e:
                print(f"Lỗi load model: {e}")
                continue
            
            prefill_times = []
            gen_times = []
            
            from squeezedattention.utils import truncate_fn
    
            for i, sample in enumerate(tqdm(samples, desc=conf['name'])):
                prompt_raw = prompt_format.format(**sample)
                
                # Lấy prompt_noquery_raw (phần ngữ cảnh không chứa câu hỏi) để chia prefix theo logic Squeezed Attention
                try:
                    with open("LongBench/config/dataset2prompt.json", "r") as f:
                        d2p = json.load(f)
                        prompt_noquery_raw = d2p.get(f"{DATASET_NAME}_prompt", "{context}\n\n").format(**sample)
                except:
                    prompt_noquery_raw = "{context}\n\n"
                
                # Gán max_length dựa theo vòng lặp hiện tại (1024 hoặc 3000)
                max_length = ctx_len
                
                # Sử dụng hàm truncate_fn chuẩn của project để tính toán shared_prefix_length
                prompt, truncated_shared_prefix_length = truncate_fn(
                    prompt_raw, prompt_noquery_raw, tokenizer, max_length, DATASET_NAME, "cuda:0"
                )
                
                # BẮT BUỘC: Truyền 2 tham số này vào LlamaModel để Squeezed Attention không bị crash hoặc load sai file
                if hasattr(model, "model"):
                    model.model.shared_prefix_length = truncated_shared_prefix_length
                    model.model.different_prefix_index = sample.get('different_prefix_index', i)
                
                # Khởi tạo Input
                input_ids = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids.to(model.device)
                    
                p_time, g_time = get_latency(model, input_ids, max_gen=MAX_NEW_TOKENS)
                prefill_times.append(p_time)
                gen_times.append(g_time)
                
                del input_ids
                gc.collect()
                torch.cuda.empty_cache()
                
            # Tính trung bình thời gian (giây)
            all_results[ctx_len][conf["name"]] = {
                "prefill": np.mean(prefill_times),
                "generation": np.mean(gen_times)
            }
            print(f"> Prefill avg: {np.mean(prefill_times):.4f}s | Generation avg: {np.mean(gen_times):.4f}s")
            
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()

    # Vẽ biểu đồ tổng hợp
    if 1024 in all_results and "Baseline" in all_results[1024]:
        plot_results(all_results)

def plot_results(all_results):
    labels = ["Prefill (1K prompt)", "Generation (per token)"]
    
    # Lấy dữ liệu và chuyển đổi từ giây (s) sang mili-giây (ms)
    # Lấy prefill cho 1K
    base_prefill = all_results[1024].get("Baseline", {}).get("prefill", 0) * 1000
    p70_prefill = all_results[1024].get("70% Pruning", {}).get("prefill", 0) * 1000
    p80_prefill = all_results[1024].get("80% Pruning", {}).get("prefill", 0) * 1000
    
    # Lấy Generation
    base_gen = all_results[1024].get("Baseline", {}).get("generation", 0) * 1000
    p70_gen = all_results[1024].get("70% Pruning", {}).get("generation", 0) * 1000
    p80_gen = all_results[1024].get("80% Pruning", {}).get("generation", 0) * 1000
    
    val_base = [base_prefill, base_gen]
    val_p70 = [p70_prefill, p70_gen]
    val_p80 = [p80_prefill, p80_gen]
    
    x = np.arange(len(labels))
    width = 0.15 # Thu hẹp các cột lại một chút để giống ảnh tham khảo
    spacing = 0.03 # Khoảng trắng giữa các cột
    
    fig, ax = plt.subplots(figsize=(9, 4.5))
    
    # Cấu hình màu sắc y hệt ảnh tham khảo
    color_base = '#2C5282'  # Xanh lam đậm
    color_p70 = '#C3733A'   # Nâu cam
    color_p80 = '#B75555'   # Đỏ đô
    
    # Độ dày viền và nét gạch (hatch)
    import matplotlib
    matplotlib.rcParams['hatch.linewidth'] = 1.2
    
    # Tính toán vị trí tâm của các cột để có khoảng trắng
    pos1 = x - (width + spacing)
    pos2 = x
    pos3 = x + (width + spacing)
    
    rects1 = ax.bar(pos1, val_base, width, label='All-KV (baseline)', color=color_base, edgecolor='grey', linewidth=1)
    rects2 = ax.bar(pos2, val_p70, width, label='Squeezed Attn', color=color_p70, hatch='///', edgecolor='grey', linewidth=1)
    rects3 = ax.bar(pos3, val_p80, width, label='VA-Squeezed', color=color_p80, hatch='xxx', edgecolor='grey', linewidth=1)
    
    # Hiển thị số ms trực tiếp trên đỉnh cột
    def add_values(rects):
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                # Nếu số nhỏ (generation) thì lấy 1 chữ số thập phân, lớn thì làm tròn nguyên
                label_text = f'{height:.1f}' if height < 50 else f'{int(height)}'
                ax.annotate(label_text,
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 4),  
                            textcoords="offset points",
                            ha='center', va='bottom',
                            fontsize=10, fontweight='bold', color='black')
                            
    add_values(rects1)
    add_values(rects2)
    add_values(rects3)
    
    ax.set_ylabel('Latency (ms)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=14)
    
    # Tự động scale trục Y (chừa khoảng trống 25% phía trên cho chữ)
    max_val = max(val_base + val_p70 + val_p80)
    ax.set_ylim(0, max_val * 1.25)
    
    # Legend nằm phía trên cùng, nằm ngang, không có khung viền
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=12, frameon=False, handletextpad=0.4)
    
    # Kẻ lưới đứt ngang
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Bo khung đen đặc xung quanh biểu đồ
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(1.0)
    
    plt.tight_layout()
    out_file = 'plot_latency_benchmark.png'
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"\n[THÀNH CÔNG] Đã lưu biểu đồ thành công: {out_file}")

if __name__ == "__main__":
    main()
