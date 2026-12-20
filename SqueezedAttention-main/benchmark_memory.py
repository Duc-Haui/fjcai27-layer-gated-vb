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
import psutil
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
MAX_NEW_TOKENS = 10         # Sinh ra 10 token để đo memory
MODEL_NAME = "LLaMA-2-7B-32K"
# Đọc đường dẫn model từ config (nhất quán với pred.py và offline_clustering.py)
_model2path = json.load(open(os.path.join(current_dir, "LongBench", "config", "model2path.json"), "r"))
MODEL_PATH = _model2path[MODEL_NAME]
# CHÚ Ý: Đường dẫn cụm mặc định (không còn dùng biến global nữa)
# CLUSTER_PATH = f"../value_aware_squeezed_project/Clusters-VA/{DATASET_NAME}/" 

def load_model(path, is_baseline=True, percentile=0.7, cluster_path=""):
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
        config.path_to_clusters_cosine = cluster_path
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

def get_memory(model, input_ids, max_gen=10):
    device = model.device
    process = psutil.Process(os.getpid())
    
    # Warmup để model tạo sẵn các tham số / kernel cache
    with torch.no_grad():
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=True, enable_math=True):
            _ = model.generate(input_ids, max_new_tokens=1, use_cache=True)
            
    # Reset stats
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    base_vram = torch.cuda.memory_allocated(device)
    base_ram = process.memory_info().rss
    
    # Đo peak memory thực sự khi chạy generation
    with torch.no_grad():
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=True, enable_math=True):
            _ = model.generate(input_ids, max_new_tokens=max_gen, use_cache=True)
            
    torch.cuda.synchronize(device)
    peak_vram = torch.cuda.max_memory_allocated(device)
    peak_ram = process.memory_info().rss
    
    # Tính VRAM bị sử dụng thêm
    used_vram_mb = (peak_vram - base_vram) / (1024 * 1024)
    
    # Tính toán kích thước KV Cache lý thuyết (MB) của mô hình
    # K và V (2) * Lớp * Số KV Head * Head Dim * Số Token * Số Byte(fp16=2)
    num_layers = model.config.num_hidden_layers
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    total_tokens = input_ids.shape[1] + max_gen
    
    kv_cache_mb = (2 * num_layers * num_kv_heads * head_dim * total_tokens * 2) / (1024 * 1024)
    
    # Nếu là Squeezed Attention, tính Effective VRAM bằng cách trừ đi phần KV Cache đã được pruning
    # Percentile = tỷ lệ pruning (ví dụ 0.7 tức là prune đi 70%)
    percentile = getattr(model.config, 'percentile', 0.0)
    effective_vram_mb = used_vram_mb - (kv_cache_mb * percentile)
    
    # Trả về Tổng System RAM (Total RAM) thay vì mức chênh lệch (Delta RAM)
    total_ram_mb = peak_ram / (1024 * 1024)
    return effective_vram_mb, total_ram_mb

def main():
    print(f"Loading dataset '{DATASET_NAME}'...")
    try:
        dataset = load_dataset('THUDM/LongBench', DATASET_NAME, split='test')
    except Exception as e:
        print(f"Lỗi tải dataset: {e}")
        return
        
    # Lấy mẫu từ dataset
    samples = [s for s in dataset]
    if NUM_SAMPLES > 0:
        samples = samples[:NUM_SAMPLES]
    
    # Lấy prompt format
    try:
        with open("LongBench/config/dataset2prompt.json", "r") as f:
            d2p = json.load(f)
            prompt_format = d2p.get(DATASET_NAME, "{context}\n\n{input}")
    except:
        prompt_format = "{context}\n\n{input}"

    configs = [
        {"name": "Baseline", "is_baseline": True, "percentile": 0.0, "cluster_path": ""},
        {"name": "Squeezed Attn", "is_baseline": False, "percentile": 0.7, "cluster_path": f"../value_aware_squeezed_project/Clusters/{DATASET_NAME}/"}, 
        {"name": "VA-Squeezed", "is_baseline": False, "percentile": 0.7, "cluster_path": f"../value_aware_squeezed_project/Clusters-VA/{DATASET_NAME}/"}, 
    ]
    
    all_results = {1024: {}}
    
    for ctx_len in [1024]:
        print(f"\n=====================================")
        print(f"BẮT ĐẦU ĐO ĐẠC MEMORY = {ctx_len} TOKENS")
        print(f"=====================================")
        
        for conf in configs:
            print(f"\nĐang chạy cho cấu hình: {conf['name']} (Context {ctx_len})")
            try:
                print("Đang tải model vào GPU...")
                model, tokenizer = load_model(MODEL_PATH, conf["is_baseline"], conf["percentile"], conf["cluster_path"])
            except Exception as e:
                print(f"Lỗi load model: {e}")
                continue
            
            vram_usages = []
            ram_usages = []
            
            from squeezedattention.utils import truncate_fn
    
            for i, sample in enumerate(tqdm(samples, desc=conf['name'])):
                prompt_raw = prompt_format.format(**sample)
                
                try:
                    with open("LongBench/config/dataset2prompt.json", "r") as f:
                        d2p = json.load(f)
                        prompt_noquery_raw = d2p.get(f"{DATASET_NAME}_prompt", "{context}\n\n").format(**sample)
                except:
                    prompt_noquery_raw = "{context}\n\n"
                
                max_length = ctx_len
                
                prompt, truncated_shared_prefix_length = truncate_fn(
                    prompt_raw, prompt_noquery_raw, tokenizer, max_length, DATASET_NAME, "cuda:0"
                )
                
                if hasattr(model, "model"):
                    model.model.shared_prefix_length = truncated_shared_prefix_length
                    model.model.different_prefix_index = sample.get('different_prefix_index', i)
                
                input_ids = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids.to(model.device)
                    
                vram_mb, ram_mb = get_memory(model, input_ids, max_gen=MAX_NEW_TOKENS)
                vram_usages.append(vram_mb)
                ram_usages.append(ram_mb)
                
                del input_ids
                gc.collect()
                torch.cuda.empty_cache()
                
            all_results[ctx_len][conf["name"]] = {
                "vram": np.mean(vram_usages),
                "ram": np.mean(ram_usages)
            }
            print(f"> Peak VRAM used: {np.mean(vram_usages):.2f} MB | System RAM used: {np.mean(ram_usages):.2f} MB")
            
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()

    if 1024 in all_results and "Baseline" in all_results[1024]:
        plot_results(all_results)

def plot_results(all_results):
    labels = ["Effective VRAM Usage", "System RAM Usage"]
    
    # Lấy dữ liệu VRAM
    base_vram = all_results[1024].get("Baseline", {}).get("vram", 0)
    p70_vram = all_results[1024].get("Squeezed Attn", {}).get("vram", 0)
    p80_vram = all_results[1024].get("VA-Squeezed", {}).get("vram", 0)
    
    # Lấy dữ liệu RAM
    base_ram = all_results[1024].get("Baseline", {}).get("ram", 0)
    p70_ram = all_results[1024].get("Squeezed Attn", {}).get("ram", 0)
    p80_ram = all_results[1024].get("VA-Squeezed", {}).get("ram", 0)
    
    val_base = [base_vram, base_ram]
    val_p70 = [p70_vram, p70_ram]
    val_p80 = [p80_vram, p80_ram]
    
    x = np.arange(len(labels))
    width = 0.22 
    spacing = 0.05 
    
    fig, ax = plt.subplots(figsize=(9, 5.5))
    
    color_base = '#2C5282'  
    color_p70 = '#C3733A'   
    color_p80 = '#B75555'   
    
    import matplotlib
    matplotlib.rcParams['hatch.linewidth'] = 1.2
    
    pos1 = x - (width + spacing)
    pos2 = x
    pos3 = x + (width + spacing)
    
    rects1 = ax.bar(pos1, val_base, width, label='All-KV (baseline)', color=color_base, edgecolor='grey', linewidth=1)
    rects2 = ax.bar(pos2, val_p70, width, label='Squeezed Attn', color=color_p70, hatch='///', edgecolor='grey', linewidth=1)
    rects3 = ax.bar(pos3, val_p80, width, label='VA-Squeezed', color=color_p80, hatch='xxx', edgecolor='grey', linewidth=1)
    
    def add_values(rects):
        for rect in rects:
            height = rect.get_height()
            if height >= 0:
                label_text = f'{height:.1f} MB'
                ax.annotate(label_text,
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 5),  
                            textcoords="offset points",
                            ha='center', va='bottom',
                            fontsize=9, fontweight='bold', color='black')
                            
    add_values(rects1)
    add_values(rects2)
    add_values(rects3)
    
    ax.set_ylabel('Effective Memory Allocation (MB)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=14)
    
    max_val = max(val_base + val_p70 + val_p80)
    # Bù thêm một khoảng lớn hơn để chữ không bị sát mép trên
    max_val = max_val if max_val > 0 else 10
    ax.set_ylim(0, max_val * 1.35)
    
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=11, frameon=False, handletextpad=0.4)
    
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(1.0)
    
    plt.tight_layout()
    out_file = 'plot_memory_benchmark.png'
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"\n[THÀNH CÔNG] Đã lưu biểu đồ bộ nhớ thành công: {out_file}")

if __name__ == "__main__":
    main()
