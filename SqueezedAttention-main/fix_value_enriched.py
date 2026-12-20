"""
Cai thanh phan (4) VALUE-ENRICHED PRUNING vao modeling_llama.py

Bo de (da kiem chung so, du so ~1e-15):
        o = (1 - W) * o'  +  W * mu_P          (CHINH XAC)
=> xuat ra o' tuong duong NGAM GIA DINH  mu_P = o'.

Thanh phan (4) thay phep gan do bang value centroid da luu san:
        W_hat  = sum_{i in P} w_i / ( sum_j w_j + sum_{obs+input} e^{q.k} )
        mu_hat = sum_{i in P} w_i * mu_v,i / sum_{i in P} w_i
        o''    = o' + clamp(lam * W_hat, 0, 1) * (mu_hat - o')
voi  w_i = N_i * exp(q.C_i / sqrt(d)),  P = tap cum bi cat.

lam doc tu bien moi truong SQ_VBLEND. lam = 0 (mac dinh) -> KHONG chay khoi
nao ca -> ket qua TRUNG BIT voi hien tai. Do la null test.

Chay:
    python fix_value_enriched.py            # va
    python fix_value_enriched.py --revert   # hoan tac
"""
import os
import re
import shutil
import sys

ML = os.path.expanduser(
    "~/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main"
    "/transformers/src/transformers/models/llama/modeling_llama.py")
BAK = ML + ".bak_vblend"

if "--revert" in sys.argv:
    if not os.path.exists(BAK):
        sys.exit("Khong co backup " + BAK)
    shutil.copy(BAK, ML)
    print("Da hoan tac tu", BAK)
    sys.exit(0)

src = open(ML, encoding="utf-8").read()
if "SQ_VBLEND" in src:
    sys.exit("Da va roi (tim thay SQ_VBLEND). Dung --revert neu muon lam lai.")

# ---------------------------------------------------------------------------
# A) Them tham so value_centroids vao chu ky LlamaAttention.forward
# ---------------------------------------------------------------------------
A_OLD = ("            recompute_context=False,\n"
         "            normalized_variance=None,\n"
         "            **kwargs,\n")
A_NEW = ("            recompute_context=False,\n"
         "            normalized_variance=None,\n"
         "            value_centroids=None,\n"
         "            **kwargs,\n")
assert src.count(A_OLD) == 1, f"A: tim thay {src.count(A_OLD)} cho (can 1)"
src = src.replace(A_OLD, A_NEW, 1)

# ---------------------------------------------------------------------------
# B) Khoi tao self.value_centroids trong LlamaModel
# ---------------------------------------------------------------------------
B_OLD = ("        self.centroid_labels_l2 = None\n"
         "        self.normalized_variance = None\n")
B_NEW = ("        self.centroid_labels_l2 = None\n"
         "        self.normalized_variance = None\n"
         "        self.value_centroids = None\n")
if src.count(B_OLD) != 1:
    print("B: khong khop mau chuan. Cac dong chua "
          "'self.normalized_variance = None':")
    for i, l in enumerate(src.split("\n"), 1):
        if "self.normalized_variance = None" in l:
            print(f"   {i}: {l!r}")
    sys.exit("B: can 1 cho, tim thay %d" % src.count(B_OLD))
src = src.replace(B_OLD, B_NEW, 1)

# ---------------------------------------------------------------------------
# C) Nap value_centroids_*.pt (chen NGAY TRUOC dong nvar_path, giu thut le)
# ---------------------------------------------------------------------------
lines = src.split("\n")
ci = [i for i, l in enumerate(lines)
      if "nvar_path = self.path_to_clusters_cosine" in l]
assert len(ci) == 1, f"C: tim thay {len(ci)} dong nvar_path (can 1)"
i = ci[0]
ind = " " * (len(lines[i]) - len(lines[i].lstrip()))
lines[i:i] = [
    ind + "# --- (4) value centroid: file da duoc luu san tu offline clustering,",
    ind + "#     truoc day KHONG dong code nao doc toi. Day la cho no duoc dung.",
    ind + "vcent_path = self.path_to_clusters_cosine + "
          "f'value_centroids_{self.different_prefix_index}_{self.num_clusters}.pt'",
    ind + "self.value_centroids = (torch.load(vcent_path)",
    ind + "                        if os.path.exists(vcent_path) else None)",
]
src = "\n".join(lines)

# ---------------------------------------------------------------------------
# D) Truyen value_centroids xuong tung layer (kwargs tu chay tiep xuong attn)
# ---------------------------------------------------------------------------
D_OLD = ("                    normalized_variance=self.normalized_variance[layer_num]"
         ".to(inputs_embeds.device) if getattr(self, 'normalized_variance', None) "
         "is not None else None,\n")
D_NEW = (D_OLD +
         "                    value_centroids=self.value_centroids[layer_num]"
         ".to(inputs_embeds.device) if getattr(self, 'value_centroids', None) "
         "is not None else None,\n")
assert src.count(D_OLD) == 1, f"D: tim thay {src.count(D_OLD)} cho (can 1)"
src = src.replace(D_OLD, D_NEW, 1)

# ---------------------------------------------------------------------------
# E) Phep pha, dat NGAY SAU loi goi SDPA cua nhanh use_centroids
# ---------------------------------------------------------------------------
E_OLD = """                attn_output = torch.nn.functional.scaled_dot_product_attention(
                    query_states.to(dtype), key_states.to(dtype), value_states.to(dtype),
                    attn_mask=decode_mask,
                    is_causal=False,
                    dropout_p=self.attention_dropout if self.training else 0.0,
                )
"""
E_NEW = E_OLD + '''
                # ========================================================
                # (4) VALUE-ENRICHED PRUNING
                #   Bo de:  o = (1-W) o' + W mu_P   (chinh xac)
                #   Xuat o' == ngam gia dinh mu_P = o'. Thay bang uoc luong
                #   tu value centroid:
                #       o'' = o' + clamp(lam*W_hat, 0, 1) * (mu_hat - o')
                #   SQ_VBLEND=0 (mac dinh) -> khoi nay KHONG chay -> trung bit.
                # ========================================================
                _lam = float(os.environ.get("SQ_VBLEND", "0.0"))
                if _lam > 0.0 and value_centroids is not None:
                    _vc = value_centroids.to(torch.float32)
                    if _vc.dim() == 4:
                        _vc = _vc.squeeze(0)                    # (H,K,Dv)
                    _C = key_centroids.to(torch.float32)
                    if _C.dim() == 4:
                        _C = _C.squeeze(0)                      # (H,K,D)
                    _N = num_keys.to(torch.float32)
                    if _N.dim() == 3:
                        _N = _N.squeeze(0)                      # (H,K)
                    _q = query_states.to(torch.float32)         # (B,H,Q,D)
                    _Ncl = centroid_labels.shape[-1]
                    _K = _C.shape[1]

                    # Cum duoc giu: moi token trong cung cum co cung diem so,
                    # nen scatter (ghi de) cho dung ket qua.
                    _ckb = torch.zeros(bsz, self.num_heads, _K,
                                       dtype=torch.uint8, device=_q.device)
                    _ckb.scatter_(-1,
                                  centroid_labels.expand(bsz, -1, -1),
                                  sp_mask[:, :, :_Ncl].to(torch.uint8))
                    _pr = (1 - _ckb).to(torch.float32).unsqueeze(2)   # (B,H,1,K)

                    # q.C_i  va  q.k cho vung LUON duoc giu (obs + input)
                    _s = torch.einsum("bhqd,hkd->bhqk", _q, _C) * sm_scale
                    _kex = key_states.to(torch.float32)[:, :, _Ncl:, :]
                    _lex = torch.einsum("bhqd,bhjd->bhqj", _q, _kex) * sm_scale
                    _lex = _lex + decode_mask[:, :, :, _Ncl:].to(torch.float32)

                    _m = torch.maximum(_s.max(-1, keepdim=True).values,
                                       _lex.max(-1, keepdim=True).values)
                    _ec = _N.unsqueeze(0).unsqueeze(2) * torch.exp(_s - _m)
                    _el = torch.exp(_lex - _m)
                    _den = _ec.sum(-1) + _el.sum(-1)                  # (B,H,Q)
                    _ecp = _ec * _pr
                    _num = _ecp.sum(-1)                               # (B,H,Q)
                    _What = _num / _den.clamp(min=1e-30)
                    _mu = torch.einsum("bhqk,hkd->bhqd", _ecp, _vc) \\
                        / _num.clamp(min=1e-30).unsqueeze(-1)

                    _c = (_lam * _What).clamp(0.0, 1.0).unsqueeze(-1)
                    _o = attn_output.to(torch.float32)
                    attn_output = (_o + _c * (_mu - _o)).to(attn_output.dtype)

                    if os.environ.get("SQ_DEBUG") == "1":
                        _dl = int(os.environ.get("SQ_DEBUG_LAYER", "0"))
                        _me = getattr(self, "layer_idx", 0)
                        if _dl < 0 or _me == _dl:
                            print(f"[VBLEND] {os.environ.get('SQ_TAG','')} "
                                  f"L{_me} lam={_lam:g} "
                                  f"W_hat_tb={_What.mean().item():.5f} "
                                  f"c_tb={_c.mean().item():.5f}", flush=True)
'''
assert src.count(E_OLD) == 1, f"E: tim thay {src.count(E_OLD)} cho (can 1)"
src = src.replace(E_OLD, E_NEW, 1)

# ---------------------------------------------------------------------------
import ast
ast.parse(src)
shutil.copy(ML, BAK)
open(ML, "w", encoding="utf-8").write(src)
print("Da va xong. Backup:", BAK)
print()
for pat in ("value_centroids=None,", "self.value_centroids = None",
            "vcent_path", "value_centroids=self.value_centroids",
            "SQ_VBLEND"):
    n = src.count(pat)
    print(f"  {pat:<40} {n} cho")
