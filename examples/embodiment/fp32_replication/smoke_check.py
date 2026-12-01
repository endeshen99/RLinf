"""G smoke check: compare an fp32 export against Start on the expert bf16-family matrices (18 blocks x q,k,v,o,gate,up,down).
Reports the fraction of entries changed in the stored dtype (fp32 export => exact), and after rounding the export to bf16
(what the eval stack deploys). Usage: smoke_check.py <export_dir> [<export_dir> ...]"""
import sys, os, json, struct, numpy as np
sys.path.insert(0, "/lambda/nfs/continual-learning/camera_ready/B"); from weight_analysis import ST
S = ST("/home/ubuntu/ckpts/step20/model.safetensors")
mats = [k for k in S.h if "gemma_expert.model.layers" in k and S.h[k]["dtype"] == "BF16" and len(S.h[k]["shape"]) == 2]
def as_f32(st, k):
    e = st.h[k]; r = np.ascontiguousarray(st.raw(k))
    return (r.view(np.uint16).astype(np.uint32) << 16).view(np.float32) if e["dtype"] == "BF16" else r.view(np.float32)
def to_bf16_bits(x):  # round-to-nearest-even fp32 -> bf16
    u = x.view(np.uint32).astype(np.uint64); return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
for d in sys.argv[1:]:
    T = ST(f"{d}/model.safetensors"); n = ch = chb = 0; dt = set(); l2 = 0.0; mx = 0.0
    for k in mats:
        a = as_f32(S, k); b = as_f32(T, k); dt.add(T.h[k]["dtype"]); n += a.size
        ch += int((a != b).sum()); chb += int((to_bf16_bits(a) != to_bf16_bits(b)).sum()); l2 += float(((a - b) ** 2).sum()); mx = max(mx, float(np.abs(a - b).max()))
    print(json.dumps(dict(export=d, stored_dtype=sorted(dt), n_entries=n, changed_frac_stored=ch / n, changed_frac_after_bf16_round=chb / n, delta_fro=l2 ** 0.5, max_abs_delta=mx, PASS_gt50pct=(ch / n) > 0.5)), flush=True)
