"""양자화 모델의 YAMNet 점수 · 비명 확률이 FP32와 얼마나 같은지 (시험셋 전체 창)."""
import io, json, sys, pathlib
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
hw = np.load(BASE / "models" / "head_fp32_weights.npz")
Wt = [hw[f"arr_{i}"] for i in range(6)]


def probs(seq, lens):
    out, o = [], 0
    for n in lens:
        s = seq[o:o + n]; o += n
        p = s.copy(); p[1:] = (s[1:] + s[:-1]) / 2
        h = np.maximum(p @ Wt[0] + Wt[1], 0); h = np.maximum(h @ Wt[2] + Wt[3], 0)
        out.append(1 / (1 + np.exp(-(h @ Wt[4] + Wt[5])))[:, 0])
    return np.concatenate(out)


THR = json.load(open(BASE / "results" / "accuracy.json", encoding="utf-8"))["rule"]["thr"]
ref = np.load(BASE / "cache" / "scores_fp32_test.npz")
pr = probs(ref["scores"], ref["lens"])
res = {}
for kind in [k for k in ("fp16", "dint8", "stock", "c3s", "c3w", "c3l", "c3lw", "c3m1", "c3m2", "c3m3", "c3a16") if (BASE / "cache" / f"scores_{k}_dev_test.npz").exists()]:
    z = np.load(BASE / "cache" / f"scores_{kind}_dev_test.npz")
    idx = {str(p): k for k, p in enumerate(z["paths"])}
    offs = np.concatenate([[0], np.cumsum(z["lens"])])
    zs = z["scores"]
    seq = np.concatenate([zs[offs[idx[str(p)]]:offs[idx[str(p)] + 1]] for p in ref["paths"]])
    a, b = seq, ref["scores"]
    cos = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    pk = probs(seq, ref["lens"])
    d = np.abs(pk - pr)
    res[kind] = dict(cos_mean=float(cos.mean()), cos_p1=float(np.percentile(cos, 1)), cos_min=float(cos.min()),
                     prob_absdiff_mean=float(d.mean()), prob_absdiff_p99=float(np.percentile(d, 99)),
                     flip_thr=float(np.mean((pk >= THR) != (pr >= THR)) * 100), n_win=int(len(cos)))
    print(kind, {k: round(v, 5) for k, v in res[kind].items()})
json.dump(res, open(BASE / "results" / "score_agreement.json", "w", encoding="utf-8"), indent=1)
