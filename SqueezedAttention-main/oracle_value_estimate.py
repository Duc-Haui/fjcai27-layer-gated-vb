"""
ORACLE: value-centroid có ước lượng được phần KV bị cắt tốt hơn cách hiện tại không?

Bối cảnh
--------
Squeezed Attention cắt bỏ một phần prefix rồi chuẩn hoá lại softmax trên phần giữ.
Với  W = khối lượng attention bị cắt,  mu_p = trung bình có trọng số của value bị cắt:

        o = (1 - W) * o'  +  W * mu_p          (ĐẲNG THỨC CHÍNH XÁC)

Xuất ra o' tương đương NGẦM GIẢ ĐỊNH  mu_p = o'.  Đề xuất value-aware thay phép gán
đó bằng value centroid đã lưu sẵn:

        o'' = (1 - W_hat) * o'  +  W_hat * mu_hat
        mu_hat = sum_{cụm bị cắt} w_i * mu_v,i ,   w_i  ∝  N_i * exp(q·C_i/sqrt(d))

Khi W_hat = W, sai số mới là W*||mu_p - mu_hat|| còn sai số cũ là W*||mu_p - o'||.
=> CHỈ CÓ LỢI KHI   ||mu_p - mu_hat||  <  ||mu_p - o'||.
Script này đo đúng bất đẳng thức đó trên dữ liệu thật, KHÔNG sửa model.

Ba nhóm số xuất ra
------------------
1. gain      = ||mu_p - o'|| - ||mu_p - mu_hat||      > 0  ⇒ ước lượng tốt hơn
2. W_hat / W = thiên lệch Jensen (exp lồi ⇒ exp(q·C) đánh giá THẤP khối lượng cụm)
3. spearman(sigma_chuan_hoa_i , ||mu_i - mu_v,i||)    ⇒ thành phần (2) của
   METHODOLOGY.md có đúng là đại lượng cần thiết không, TRONG ngữ cảnh xấp xỉ

Kèm theo: ||o - o'|| (sai số hiện tại) vs ||o - o''|| (sau khi bù) — sai số đầu-cuối.

Cách dùng
---------
    cd <REPO>                       # thư mục chứa LongBench/, utils/, transformers/
    export PYTHONPATH="../value_aware_squeezed_project:$PYTHONPATH"
    python oracle_value_estimate.py LLaMA-2-7B-32K \
        --dataset multifieldqa_en \
        --path_to_clusters ../Clusters-E1-b0-g0-s0/ \
        --percentile 0.9 --percent_clusters 5 --obs_window 100 \
        --max_samples 50 --n_query 8 \
        --load_awq --awq_model_path <duong_dan_AWQ> \
        --out /tmp/oracle

Thư mục cluster PHẢI còn value_centroids_*.pt (tức chạy clustering với
SQ_RM_CLUSTERS=0 trước).
"""

import argparse
import glob
import json
import os
import sys
import types

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "transformers", "src")))

# Chặn các module transformers không cần, giống offline_clustering_value_aware.py
class DummyRMSNorm: pass
class DummyModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return DummyRMSNorm
for _m in ['gemma2', 'phi3', 'qwen3', 'qwen2_moe', 'mamba', 'jamba']:
    _full = f"transformers.models.{_m}.modeling_{_m}"
    sys.modules[_full] = DummyModule(_full)
    sys.modules[f"transformers.models.{_m}"] = DummyModule(f"transformers.models.{_m}")

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from utils.model_parse import parse_model, get_layers          # noqa
from squeezedattention.utils import truncate_fn                # noqa


# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=str)
    p.add_argument("--dataset", type=str, default="multifieldqa_en")
    p.add_argument("--path_to_clusters", type=str, required=True,
                   help="Thư mục CHA; script tự nối thêm <dataset>/")
    p.add_argument("--percentile", type=float, default=0.9)
    p.add_argument("--percent_clusters", type=int, default=5)
    p.add_argument("--obs_window", type=int, default=100)
    p.add_argument("--max_samples", type=int, default=50)
    p.add_argument("--n_query", type=int, default=8,
                   help="Số query token (lấy cách đều trong phần input) để đo")
    p.add_argument("--gamma", type=float, default=None,
                   help="Ghi đè gamma. Mặc định lấy từ global_threshold_*.pt")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--load_awq", action="store_true")
    p.add_argument("--awq_model_path", type=str, default="")
    p.add_argument("--out", type=str, default="/tmp/oracle")
    return p.parse_args()


def load_model(args, DEV):
    model2path = json.load(open("LongBench/config/model2path.json"))
    model_path = model2path[args.model]
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

    if args.load_awq:
        cfg = LlamaConfig.from_pretrained(args.awq_model_path)
        orig = LlamaConfig.from_pretrained(model_path)
        for attr in ("rope_scaling", "max_position_embeddings"):
            if hasattr(orig, attr):
                setattr(cfg, attr, getattr(orig, attr))
        cfg.return_qkv_states = True
        cfg._flash_attn_2_enabled = False
        cfg._attn_implementation = "sdpa"
        cfg.use_centroids = False            # đường FULL attention: ta tự cắt sau
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.awq_model_path, config=cfg, torch_dtype=torch.float16,
            device_map={"": DEV}, low_cpu_mem_usage=True)
    else:
        cfg = LlamaConfig.from_pretrained(model_path)
        cfg.return_qkv_states = True
        cfg._flash_attn_2_enabled = False
        cfg._attn_implementation = "sdpa"
        cfg.use_centroids = False
        model = LlamaForCausalLM.from_pretrained(
            model_path, config=cfg, torch_dtype=torch.float16,
            device_map={"": DEV}, trust_remote_code=True,
            attn_implementation="sdpa")
    model.eval()
    return model, tokenizer, model_path


def _load_cluster(cdir, dataidx, K):
    """Trả về dict các tensor của một sample, hoặc None nếu thiếu file."""
    def _p(stem, k):
        return os.path.join(cdir, f"{stem}_{dataidx}_{k}.pt")

    if not os.path.exists(_p("centroids_tensor_dict", K)):
        # K tính lại có thể lệch 1 do làm tròn -> dò bằng glob
        g = glob.glob(os.path.join(cdir, f"centroids_tensor_dict_{dataidx}_*.pt"))
        if not g:
            return None
        K = int(os.path.basename(g[0]).rsplit("_", 1)[1][:-3])

    need = ["centroids_tensor_dict", "centroids_labels_dict",
            "global_threshold", "value_centroids", "normalized_variance"]
    out = {}
    for stem in need:
        path = _p(stem, K)
        if not os.path.exists(path):
            return {"__missing__": path}
        out[stem] = torch.load(path, map_location="cpu")
    out["__K__"] = K
    return out


def _spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean(); ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


QCOLS = (["head", "qpos", "W", "W_hat", "W_hatJ",
          "d_now", "d_est", "d_estJ", "err_now", "err_new", "o_norm"]
         + [f"e_{src}_lam{l}" for src in ("raw", "jen")
            for l in ("0.25", "0.5", "0.75", "1.0")])


# ---------------------------------------------------------------------------
@torch.no_grad()
def analyse_layer(q_in, k_all, v_all, sp_len, obs, C, labels, nvar, vcent,
                  T, gamma, n_query, dev):
    """
    q_in  : (H, Qtot, D)  query CỦA PHẦN INPUT (sau shared prefix) — đúng thứ
            mà modeling_llama dùng (query_states_input_only)
    k_all : (H, Ltot, D)  key toàn bộ (prefix + input)
    v_all : (H, Ltot, Dv)
    Trả về (rows_query, rows_cluster) dạng list các tuple.
    """
    H, Qtot, D = q_in.shape
    Ltot = k_all.shape[1]
    Dv = v_all.shape[-1]
    Ncl = labels.shape[-1]                   # số token ĐƯỢC phân cụm = sp_len - obs
    K = C.shape[1]
    sm = 1.0 / (D ** 0.5)

    q_in = q_in.to(dev).float()
    k_all = k_all.to(dev).float()
    v_all = v_all.to(dev).float()
    C = C.to(dev).float()
    labels = labels.to(dev).long()
    nvar = nvar.to(dev).float()
    vcent = vcent.to(dev).float()

    # --- 1. Đếm key mỗi cụm -------------------------------------------------
    N_i = torch.zeros(H, K, device=dev)
    N_i.scatter_add_(1, labels, torch.ones_like(labels, dtype=torch.float32))

    # --- 2. TÁI TẠO CHÍNH XÁC mask của modeling_llama ------------------------
    #      (dùng TẤT CẢ query input, trừ max, trung bình theo query, boost, so T)
    s_all = torch.einsum("hqd,hkd->hqk", q_in, C) * sm          # (H,Qtot,K)
    s_all = s_all - s_all.max(dim=-1, keepdim=True).values
    e_all = torch.exp(s_all)
    den = (N_i.unsqueeze(1) * e_all).sum(-1, keepdim=True)
    S = e_all / (den + 1e-12)
    avg = S.mean(dim=1)                                          # (H,K)
    if gamma != 0.0:
        avg = avg * (1.0 + gamma * nvar)
    avg = avg.masked_fill(N_i == 0, float("-inf"))
    keep_cluster = avg > T                                       # (H,K)
    prune_tok = ~torch.gather(keep_cluster, 1, labels)           # (H,Ncl)

    # --- 3. Chọn query để đo -------------------------------------------------
    nq = min(n_query, Qtot)
    idx = torch.linspace(0, Qtot - 1, nq).long().to(dev)
    q_sel = q_in[:, idx, :]                                      # (H,nq,D)
    pos_abs = (sp_len + idx)                                     # vị trí tuyệt đối

    # --- 4. Attention THẬT, đầy đủ, có causal cho phần input -----------------
    logits = torch.einsum("hqd,hjd->hqj", q_sel, k_all) * sm     # (H,nq,Ltot)
    arange = torch.arange(Ltot, device=dev).view(1, 1, -1)
    allowed = arange <= pos_abs.view(1, -1, 1)
    logits = logits.masked_fill(~allowed, float("-inf"))
    a = torch.softmax(logits, dim=-1)                            # (H,nq,Ltot)

    prune_full = torch.zeros(H, nq, Ltot, device=dev, dtype=torch.bool)
    prune_full[:, :, :Ncl] = prune_tok.unsqueeze(1)

    a_p = a * prune_full
    W = a_p.sum(-1)                                              # (H,nq)
    o = torch.einsum("hqj,hjd->hqd", a, v_all)
    num_p = torch.einsum("hqj,hjd->hqd", a_p, v_all)
    Wc = W.clamp(min=1e-9).unsqueeze(-1)
    mu_p = num_p / Wc
    o_pr = (o - num_p) / (1.0 - W).clamp(min=1e-9).unsqueeze(-1)

    # --- 5. ƯỚC LƯỢNG từ centroid (dùng CHUNG một max để cùng thang) --------
    s_sel = torch.einsum("hqd,hkd->hqk", q_sel, C) * sm          # (H,nq,K)
    mm = torch.maximum(
        s_sel.max(-1).values,
        logits.masked_fill(~allowed, -1e30).max(-1).values)       # (H,nq)
    mm = mm.unsqueeze(-1)
    ec = torch.exp(s_sel - mm) * N_i.unsqueeze(1)                # (H,nq,K)
    # phần obs + input được tính CHÍNH XÁC (không nằm trong cụm nào)
    el = torch.exp(logits - mm) * allowed
    den_est = ec.sum(-1) + el[:, :, Ncl:].sum(-1)                # (H,nq)
    pr_cl = (~keep_cluster).unsqueeze(1).float()
    num_est = (ec * pr_cl).sum(-1)
    W_hat = num_est / den_est.clamp(min=1e-30)
    mu_hat = torch.einsum("hqk,hkd->hqd", ec * pr_cl, vcent) / \
        num_est.clamp(min=1e-30).unsqueeze(-1)

    # --- 5b. HIEU CHINH JENSEN bang phuong sai KEY noi cum -----------------
    # E_n[exp(q.k_n/sqrt(D))] ~= exp(q.C_i/sqrt(D) + Var/2),
    # Var = (1/D^2) q^T Cov_i q ~= ||q||^2 * s_i / D^2   (gia dinh dang huong)
    # s_i = E_n ||k_n - C_i||^2  -> MOT so vo huong moi cum
    k_cl = k_all[:, :Ncl, :]
    Cg = torch.gather(C, 1, labels.unsqueeze(-1).expand(-1, -1, D))
    sq = (k_cl - Cg).pow(2).sum(-1)
    s_i = torch.zeros(H, K, device=dev)
    s_i.scatter_add_(1, labels, sq)
    s_i = s_i / N_i.clamp(min=1)
    qn2 = q_sel.pow(2).sum(-1)
    corr = torch.exp((qn2.unsqueeze(-1) * s_i.unsqueeze(1)) / (2.0 * D * D)).clamp(max=1e6)
    ecJ = ec * corr
    den_estJ = ecJ.sum(-1) + el[:, :, Ncl:].sum(-1)
    num_estJ = (ecJ * pr_cl).sum(-1)
    W_hatJ = num_estJ / den_estJ.clamp(min=1e-30)
    mu_hatJ = torch.einsum("hqk,hkd->hqd", ecJ * pr_cl, vcent) / \
        num_estJ.clamp(min=1e-30).unsqueeze(-1)

    o_dpr = (1.0 - W_hat).unsqueeze(-1) * o_pr + W_hat.unsqueeze(-1) * mu_hat

    # --- 5c. PHA CO CHAN, CO GIAM CHAN --------------------------------------
    LAMS = (0.25, 0.5, 0.75, 1.0)
    errs = []
    for W_e, mu_e in ((W_hat, mu_hat), (W_hatJ, mu_hatJ)):
        for lam in LAMS:
            c = (lam * W_e).clamp(0.0, 1.0).unsqueeze(-1)
            errs.append((o - (o_pr + c * (mu_e - o_pr))).norm(dim=-1))

    # --- 6. Các đại lượng cần ------------------------------------------------
    d_now = (mu_p - o_pr).norm(dim=-1)        # ||mu_p - o'||     (cách hiện tại)
    d_est = (mu_p - mu_hat).norm(dim=-1)      # ||mu_p - mu_hat|| (ước lượng mới)
    err_now = (o - o_pr).norm(dim=-1)
    err_new = (o - o_dpr).norm(dim=-1)
    o_norm = o.norm(dim=-1).clamp(min=1e-9)

    d_estJ = (mu_p - mu_hatJ).norm(dim=-1)

    valid = (W > 1e-6) & (num_est > 0)
    rows_q = []
    vi = valid.nonzero(as_tuple=False)
    for h, qi in vi.tolist():
        rows_q.append((
            h, int(pos_abs[qi].item()),
            float(W[h, qi]), float(W_hat[h, qi]), float(W_hatJ[h, qi]),
            float(d_now[h, qi]), float(d_est[h, qi]), float(d_estJ[h, qi]),
            float(err_now[h, qi]), float(err_new[h, qi]),
            float(o_norm[h, qi]),
        ) + tuple(float(e[h, qi]) for e in errs))

    # --- 7. Chẩn đoán theo TỪNG CỤM -----------------------------------------
    # mu_i = trung bình value CÓ TRỌNG SỐ attention trong cụm i
    # so với mu_v,i = trung bình KHÔNG trọng số (thứ đang lưu)
    a_cl = a[:, :, :Ncl].sum(dim=1)                              # (H,Ncl)
    aw = torch.zeros(H, K, device=dev)
    aw.scatter_add_(1, labels, a_cl)
    vnum = torch.zeros(H, K, Dv, device=dev)
    vnum.scatter_add_(1, labels.unsqueeze(-1).expand(-1, -1, Dv),
                      a_cl.unsqueeze(-1) * v_all[:, :Ncl, :])
    mu_i = vnum / aw.clamp(min=1e-12).unsqueeze(-1)
    err_i = (mu_i - vcent).norm(dim=-1)                          # (H,K)

    sel = (~keep_cluster) & (aw > 1e-8) & (N_i > 1)
    rows_c = []
    ci = sel.nonzero(as_tuple=False)
    for h, k in ci.tolist():
        rows_c.append((h, k, float(nvar[h, k]), float(err_i[h, k]),
                       float(aw[h, k]), int(N_i[h, k].item())))
    return rows_q, rows_c


# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    DEV = torch.device(f"cuda:{args.device}")
    obs = args.obs_window

    model, tokenizer, model_path = load_model(args, DEV)
    max_length = json.load(open("LongBench/config/model2maxlen.json"))[args.model]

    from datasets import load_dataset
    data = list(load_dataset("THUDM/LongBench", args.dataset, split="test"))
    if args.max_samples > 0:
        data = data[:args.max_samples]

    d2p = json.load(open("LongBench/config/dataset2prompt.json"))
    fmt, fmt_only = d2p[args.dataset], d2p[args.dataset + "_prompt"]

    cdir = os.path.join(args.path_to_clusters, args.dataset)
    if not os.path.isdir(cdir):
        cdir = args.path_to_clusters
    print(f"[i] Thư mục cluster: {cdir}")

    # ---- độ dài prefix chung -------------------------------------------------
    sp_lens = {}
    for i, d in enumerate(data):
        _, sl = truncate_fn(fmt.format(**d), fmt_only.format(**d),
                            tokenizer, max_length, args.dataset, DEV)
        sp_lens[i] = sl

    # ---- hook: q CHỈ phần input, k/v đầy đủ, đẩy về CPU ---------------------
    Q, Kk, V = [], [], []
    state = {"sp": 0}

    def hook(module, inp, out):
        _, qkv, _ = out
        q, k, v = qkv
        Q.append(q[:, :, state["sp"]:].detach().to("cpu"))
        Kk.append(k.detach().to("cpu"))
        V.append(v.detach().to("cpu"))

    for layer in get_layers(model, parse_model(model)):
        layer.self_attn.register_forward_hook(hook)

    rows_q_all, rows_c_all = [], []
    skipped = 0

    for di, d in enumerate(tqdm(data, desc="oracle")):
        Q.clear(); Kk.clear(); V.clear()
        sp = sp_lens[di]
        state["sp"] = sp
        ncl = sp - obs
        Kn = max(1, int(args.percent_clusters / 100.0 * ncl))

        cl = _load_cluster(cdir, di, Kn)
        if cl is None or "__missing__" in (cl or {}):
            skipped += 1
            if skipped <= 3:
                print(f"  [skip] sample {di}: thiếu "
                      f"{cl['__missing__'] if cl else 'centroids_tensor_dict'}")
            continue

        tdict = cl["global_threshold"]
        if args.percentile not in tdict:
            print(f"  [skip] sample {di}: tdict không có percentile "
                  f"{args.percentile} (có: {[k for k in tdict if isinstance(k, float)]})")
            skipped += 1
            continue
        T = float(tdict[args.percentile])
        gamma = args.gamma if args.gamma is not None else float(tdict.get("gamma", 0.0))

        prompt, _ = truncate_fn(fmt.format(**d), fmt_only.format(**d),
                                tokenizer, max_length, args.dataset, DEV)
        ids = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids.to(DEV)
        with torch.no_grad():
            model.generate(ids, do_sample=False, max_new_tokens=1,
                           use_cache=False, output_attentions=False)
        del ids
        torch.cuda.empty_cache()

        for L in range(len(Kk)):
            q_in = Q[L].squeeze(0)
            k_all = Kk[L].squeeze(0)
            v_all = V[L].squeeze(0)
            if q_in.shape[1] == 0:
                continue
            # GQA: nhân bản kv head nếu cần
            if k_all.shape[0] != q_in.shape[0]:
                rep = q_in.shape[0] // k_all.shape[0]
                k_all = k_all.repeat_interleave(rep, dim=0)
                v_all = v_all.repeat_interleave(rep, dim=0)

            rq, rc = analyse_layer(
                q_in, k_all, v_all, sp, obs,
                cl["centroids_tensor_dict"][L].squeeze(0),
                cl["centroids_labels_dict"][L].squeeze(0),
                cl["normalized_variance"][L].squeeze(0),
                cl["value_centroids"][L].squeeze(0),
                T, gamma, args.n_query, DEV)
            rows_q_all += [(di, L) + r for r in rq]
            rows_c_all += [(di, L) + r for r in rc]

        Q.clear(); Kk.clear(); V.clear()
        torch.cuda.empty_cache()

    if not rows_q_all:
        print("KHONG CO DU LIEU. Kiem tra thu muc cluster va --percentile.")
        return

    # ---- ghi CSV -------------------------------------------------------------
    fq = args.out + "_query.csv"
    fc = args.out + "_cluster.csv"
    with open(fq, "w") as f:
        f.write(",".join(["sample", "layer"] + QCOLS) + "\n")
        for r in rows_q_all:
            f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x)
                             for x in r) + "\n")
    with open(fc, "w") as f:
        f.write("sample,layer,head,cluster,nvar,err_i,attn_w,n_i\n")
        for r in rows_c_all:
            f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x)
                             for x in r) + "\n")

    A = np.array([r[2:] for r in rows_q_all], dtype=np.float64)
    col = {n: A[:, i] for i, n in enumerate(QCOLS)}
    W, W_hat, W_hatJ = col["W"], col["W_hat"], col["W_hatJ"]
    d_now, d_est, d_estJ = col["d_now"], col["d_est"], col["d_estJ"]
    err_now, err_new, o_norm = col["err_now"], col["err_new"], col["o_norm"]
    gain = d_now - d_est

    def pr(name, v):
        print(f"  {name:<34} tb={np.mean(v):9.4f}  trung vi={np.median(v):9.4f}"
              f"  p10={np.percentile(v,10):9.4f}  p90={np.percentile(v,90):9.4f}")

    print("\n" + "=" * 78)
    print(f"ORACLE — {args.dataset} | percentile={args.percentile} | gamma={gamma}")
    print(f"n = {len(A)} bộ (layer,head,query) trên {len(set(r[0] for r in rows_q_all))} mẫu")
    print("=" * 78)
    print("\n[1] ƯỚC LƯỢNG CÓ TỐT HƠN CÁCH HIỆN TẠI KHÔNG")
    pr("||mu_p - o'||     (hien tai)", d_now)
    pr("||mu_p - mu_hat|| (uoc luong)", d_est)
    pr("gain = hien tai - uoc luong", gain)
    print(f"  --> ti le truong hop uoc luong TOT HON : {100*np.mean(gain>0):.1f}%")

    print("\n[2] THIEN LECH JENSEN")
    pr("W          (that)", W)
    pr("W_hat      (uoc luong)", W_hat)
    pr("W_hat / W", W_hat / np.maximum(W, 1e-9))

    print("\n[3] SAI SO DAU-CUOI")
    pr("||o - o'||  / ||o||  (hien tai)", err_now / o_norm)
    pr("||o - o''|| / ||o||  (sau bu)", err_new / o_norm)
    imp = (err_now - err_new) / np.maximum(err_now, 1e-12)
    pr("giam tuong doi", imp)
    print(f"  --> ti le truong hop SAI SO GIAM      : {100*np.mean(err_new<err_now):.1f}%")

    print("\n[3b] PHA CO CHAN:  o'' = o' + clamp(lam*W_hat, 0, 1) * (mu_hat - o')")
    print(f"  {'bien the':<18}{'sai so tb':>12}{'trung vi':>11}"
          f"{'% cai thien':>13}{'p10 giam':>11}")
    rel0 = err_now / o_norm
    print(f"  {'(khong bu)':<18}{np.mean(rel0):12.4f}{np.median(rel0):11.4f}"
          f"{'-':>13}{'-':>11}")
    for nm in QCOLS:
        if not nm.startswith("e_"):
            continue
        e = col[nm]
        rel = e / o_norm
        red = (err_now - e) / np.maximum(err_now, 1e-12)
        print(f"  {nm[2:]:<18}{np.mean(rel):12.4f}{np.median(rel):11.4f}"
              f"{100*np.mean(e < err_now):12.1f}%{np.percentile(red, 10):11.4f}")
    print("  (raw = W_hat tho | jen = da hieu chinh Jensen bang phuong sai key)")
    pr("d_estJ = ||mu_p - mu_hat_Jensen||", d_estJ)

    if rows_c_all:
        Bc = np.array([r[4:6] for r in rows_c_all], dtype=np.float64)
        rho = _spearman(Bc[:, 0], Bc[:, 1])
        print("\n[4] PHUONG SAI NOI CUM CO PHAI DAI LUONG DUNG KHONG")
        print(f"  spearman( sigma_chuan_hoa_i , ||mu_i - mu_v,i|| ) = {rho:+.4f}"
              f"   (n={len(Bc)})")
        print("  > 0.3  : co, thanh phan (2) cua METHODOLOGY dung TRONG ngu canh xap xi")
        print("  ~ 0    : khong, phuong sai khong du bao duoc sai so xap xi")

    best, best_m = None, float(np.mean(err_now / o_norm))
    for nm in QCOLS:
        if nm.startswith("e_") and float(np.mean(col[nm] / o_norm)) < best_m:
            best, best_m = nm[2:], float(np.mean(col[nm] / o_norm))
    print("\n" + "=" * 78)
    print("KET LUAN")
    if best is not None:
        print(f"  Bien the TOT NHAT theo sai so trung binh: {best}"
              f"   ({best_m:.4f} vs {np.mean(err_now/o_norm):.4f} khi khong bu)")
    else:
        print("  KHONG bien the nao ha duoc sai so TRUNG BINH -> duoi nang chua cat het.")
    if np.median(gain) > 0 and np.mean(err_new < err_now) > 0.5:
        print("  -> UOC LUONG CO LOI. Dang de cai vao modeling_llama.py.")
        r = np.median(W_hat / np.maximum(W, 1e-9))
        if r < 0.7 or r > 1.4:
            print(f"     Nhung W_hat/W = {r:.2f} lech nhieu -> hieu chinh Jensen truoc.")
    else:
        print("  -> UOC LUONG KHONG CO LOI. o' von da la phep gan tot hon centroid.")
        print("     Bac bo bang du lieu that; khong can sua model.")
    print("=" * 78)
    print(f"\nCSV: {fq}\n     {fc}")


if __name__ == "__main__":
    main()
