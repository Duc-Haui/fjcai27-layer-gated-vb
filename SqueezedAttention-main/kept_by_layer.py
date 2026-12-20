#!/usr/bin/env python3
"""
Tong hop kept% THEO TUNG LAYER tu log [SQDBG].

Vi sao can: bai bao dung MOT nguong toan cuc cho ca 32 layer, va Figure 6 cho
thay hai layer dau co phan bo attention PHANG nen can nhieu key hon. Nghia la
kept% khac nhau giua cac layer la THIET KE, khong phai loi. Chi nhin layer 0 ->
ket luan sai ve kept% tong the.

Chay lai pred voi SQ_DEBUG_LAYER=-1 de in moi layer, roi dua log vao day:

    SQ_DEBUG=1 SQ_DEBUG_LAYER=-1 SQ_SELECT_MODE=threshold SQ_LIMIT=3 \\
        bash run_E1.sh 2>&1 | tee /content/thr.log
    python kept_by_layer.py /content/thr.log
"""
import re
import sys
from collections import defaultdict


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    per_layer = defaultdict(list)
    mode = "?"
    target = None
    for path in sys.argv[1:]:
        for line in open(path, encoding="utf-8", errors="ignore"):
            if "[SQDBG]" not in line:
                continue
            m = re.search(r"\bL(\d+)\b", line)
            k = re.search(r"kept=([0-9.]+)", line)
            if not (m and k):
                continue
            per_layer[int(m.group(1))].append(float(k.group(1)))
            mm = re.search(r"mode=(\w+)", line)
            if mm:
                mode = mm.group(1)
            tt = re.search(r"target=([0-9.]+)", line)
            if tt:
                target = float(tt.group(1))

    if not per_layer:
        print("Khong thay dong [SQDBG] nao. Da chay voi SQ_DEBUG=1 chua?")
        return

    layers = sorted(per_layer)
    print("=" * 66)
    print(f"KEPT% THEO LAYER   mode={mode}   target={target if target else '?'}")
    print("=" * 66)
    if len(layers) == 1:
        print(f"  CHI CO layer {layers[0]} trong log.")
        print("  Chay lai voi SQ_DEBUG_LAYER=-1 de in moi layer,")
        print("  neu khong con so tong the van chua ket luan duoc.")
        print()

    print(f"{'layer':>6} {'n':>6} {'kept% TB':>10} {'min':>8} {'max':>8}")
    print("-" * 66)
    tong = []
    for L in layers:
        v = per_layer[L]
        tb = sum(v) / len(v)
        tong.extend(v)
        bar = "#" * int(round(tb * 40))
        print(f"{L:>6} {len(v):>6} {100*tb:>9.1f}% {100*min(v):>7.1f}% {100*max(v):>7.1f}%  {bar}")
    print("-" * 66)
    chung = sum(tong) / len(tong)
    print(f"{'TAT CA':>6} {len(tong):>6} {100*chung:>9.1f}%")
    print()
    if target:
        print(f"  muc tieu = {100*target:.1f}%   thuc te (moi layer) = {100*chung:.1f}%"
              f"   ratio = {chung/target:.2f}x")
        print()
        if len(layers) < 4:
            print("  [!] Chua du layer de ket luan. Can SQ_DEBUG_LAYER=-1.")
        elif abs(chung - target) / target <= 0.15:
            print("  => Tong the BAM SAT muc tieu. Chenh lech giua cac layer la")
            print("     co y do (nguong toan cuc phan bo lai giua layer va head),")
            print("     dung nhu bai bao mo ta. Hieu chuan KHONG hong.")
        else:
            print("  => Tong the LECH xa muc tieu -> hieu chuan offline that su sai,")
            print("     khong phai chi la chenh lech giua cac layer.")


if __name__ == "__main__":
    main()
