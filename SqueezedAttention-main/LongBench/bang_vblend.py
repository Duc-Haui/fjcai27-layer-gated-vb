"""
Bang ket qua cho nhanh VALUE-ENRICHED PRUNING (SQ_VBLEND).

Quet tat ca thu muc pred_E1_b0_g0_s*_thr_vb*[_shuf] cong cac moc tham chieu
(All KV, Squeezed, E1 thuong), cham diem qa_f1 va in bang mean +- std.

Cot Budget: ngoai KV cache cua token giu lai + key centroid, nhanh VBLEND
con luu them value centroid (K x D_v moi layer-head) -> cot "Budget+" phan
anh chi phi luu tru THUC TE, de so sanh cho cong bang.

Chay TU THU MUC LongBench cua repo:
    cd <REPO>/LongBench
    python bang_vblend.py                 # mac dinh muc nen 0.9
    python bang_vblend.py --perc 0.7
"""
import argparse
import glob
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.getcwd())
from metrics import qa_f1_score  # noqa: E402

DS = "multifieldqa_en"
PERC_CLUSTERS = 0.05          # K = 5% so voi do dai prefix da cluster
HEAD_DIM = 128                # D_k = D_v


def score(path):
    if not os.path.exists(path):
        return None
    sc = [max(qa_f1_score(o["pred"], a) for a in o["answers"])
          for o in map(json.loads, open(path, encoding="utf-8"))]
    return (100.0 * sum(sc) / len(sc), len(sc)) if sc else None


def budgets(keep_frac, with_vcent):
    """Tra ve (budget KV goc, budget da tinh value centroid).
    Don vi: ty le so voi KV cache day du (N * (D_k + D_v))."""
    base = keep_frac + PERC_CLUSTERS * HEAD_DIM / (2.0 * HEAD_DIM)
    plus = base + (PERC_CLUSTERS * HEAD_DIM / (2.0 * HEAD_DIM) if with_vcent else 0.0)
    return base, plus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perc", type=str, default="0.9")
    ap.add_argument("--dataset", type=str, default=DS)
    args = ap.parse_args()
    P, ds = args.perc, args.dataset
    sub = f"*PERC{P}"

    rows = []     # (ten, keep_frac, co_value_centroid, {seed: (f1, n)})

    # ---- All KV -----------------------------------------------------------
    for pat in ("pred_baseline", "pred_baseline_ml5000"):
        hits = glob.glob(os.path.join(pat, "*", f"{ds}.jsonl"))
        if hits:
            r = score(hits[0])
            if r:
                rows.append(("All KV (full)", 1.0, False, {"-": r}))
            break

    # ---- Squeezed goc -----------------------------------------------------
    d = {}
    for s in ("0", "1", "2"):
        h = glob.glob(os.path.join(f"pred_s{s}_thr", sub, f"{ds}.jsonl"))
        if h:
            r = score(h[0])
            if r:
                d[s] = r
    if d:
        rows.append((f"Squeezed-{int(float(P)*100)}%", 1 - float(P), False, d))

    # ---- E1 thuong (khong VBLEND) ----------------------------------------
    d = {}
    for s in ("0", "1", "2"):
        h = glob.glob(os.path.join(f"pred_E1_b0_g0_s{s}_thr", sub, f"{ds}.jsonl"))
        if h:
            r = score(h[0])
            if r:
                d[s] = r
    if d:
        rows.append(("E1(b=0,g=0)", 1 - float(P), False, d))

    # ---- Cac nhanh VBLEND -------------------------------------------------
    grp = {}
    for p in glob.glob(f"pred_E1_b0_g0_s*_thr_vb*/{sub}/{ds}.jsonl"):
        m = re.search(r"_s(\d+)_thr_vb([\d.]+)((?:_[a-z]+)*)/", p)
        if not m:
            continue
        key = (float(m.group(2)), m.group(3))
        r = score(p)
        if r:
            grp.setdefault(key, {})[m.group(1)] = r
    for (lam, shuf), d in sorted(grp.items()):
        _t = {"": "", "_shuf": "  [GIA-DUOC]"}.get(shuf,
              "  [" + shuf.strip("_").upper() + "]")
        name = f"VBLEND lam={lam:g}" + _t
        # Chi nhanh "cluster" moi luu K value centroid moi head. Nhanh
        # "mean" chi 1 vector/head (~1/244 chi phi) va "zero" khong luu gi
        # -> KHONG cong vao Budget+, neu khong la tinh phi oan.
        _vc = lam > 0 and "mean" not in shuf and "zero" not in shuf
        rows.append((name, 1 - float(P), _vc, d))

    # ---- In bang ----------------------------------------------------------
    print("=" * 96)
    print(f"VALUE-ENRICHED PRUNING — {ds} | muc nen {P} | chon cum: threshold")
    print("=" * 96)
    print(f"{'Config':<26}{'Budget':>8}{'Budget+':>9}{'n':>4}{'mean':>8}"
          f"{'std':>7}   diem tung seed")
    print("-" * 96)

    base_ref = None
    for name, keep, vc, d in rows:
        vals = [v[0] for v in d.values() if v[1] == 150]
        incomplete = [k for k, v in d.items() if v[1] != 150]
        b, bp = budgets(keep, vc) if keep < 1.0 else (1.0, 1.0)
        per = "  ".join(f"s{k}={v[0]:.2f}" for k, v in sorted(d.items()))
        if incomplete:
            per += f"   (chua xong: {','.join(incomplete)})"
        mean = st.mean(vals) if vals else float("nan")
        sd = st.stdev(vals) if len(vals) > 1 else float("nan")
        sds = f"{sd:7.2f}" if len(vals) > 1 else f"{'-':>7}"
        print(f"{name:<26}{b:8.3f}{bp:9.3f}{len(vals):4d}{mean:8.2f}{sds}   {per}")
        if name.startswith("VBLEND lam=0 ") or name == "VBLEND lam=0":
            base_ref = mean
    print("-" * 96)

    allkv = next((st.mean([v[0] for v in d.values()])
                  for n, _, _, d in rows if n.startswith("All KV")), None)
    if allkv and base_ref == base_ref:   # not NaN
        gap = allkv - base_ref
        print(f"Khoang cach lam=0 -> All KV: {gap:.2f} diem")
        for name, _, _, d in rows:
            if not name.startswith("VBLEND") or "lam=0 " in name or name.endswith("lam=0"):
                continue
            vals = [v[0] for v in d.values() if v[1] == 150]
            if not vals:
                continue
            rec = st.mean(vals) - base_ref
            print(f"   {name:<26} phuc hoi {rec:+.2f}  = {100*rec/gap:5.1f}% khoang cach")
    print()
    print("Budget  = KV token giu lai + key centroid")
    print("Budget+ = cong them value centroid (chi phi THUC TE cua VBLEND)")


if __name__ == "__main__":
    main()
