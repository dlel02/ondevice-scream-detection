"""평가 프로토콜 2-1 정확도 평가.
- 판정 : 창 점수 2창 평균 → head → 비명 확률 ≥ 임계값인 창이 연속 K개면 경보
- 감지 : 경보 창(0.975 s)이 비명 구간과 겹치면 감지 성공, 구간 밖에서만 경보 → 감지 실패(구간 밖 경보로 따로 집계)
- 정상 시료에서 경보가 나면 오경보(FP)
- 임계값 · K는 FP32(기준선 A) 개발셋에서 F1 최대로 선정하고 모든 실험군에 같은 값 적용"""
import csv, io, json, sys, pathlib
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
SR, W, HOP, POOL = 16000, 15600, 7800, 2
meta = {r["path"]: r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig"))}
hw = np.load(BASE / "models" / "head_fp32_weights.npz")
Wt = [hw[f"arr_{i}"] for i in range(6)]


def head(x):
    h = np.maximum(x @ Wt[0] + Wt[1], 0)
    h = np.maximum(h @ Wt[2] + Wt[3], 0)
    return 1 / (1 + np.exp(-(h @ Wt[4] + Wt[5])))[:, 0]


def load(kind, split, head_fn=None):
    head_fn = head_fn or head
    f = BASE / "cache" / f"scores_{kind}_{split}.npz"
    if not f.exists():
        f = BASE / "cache" / f"scores_{kind}_dev_test.npz"
    z = np.load(f)
    offs = np.concatenate([[0], np.cumsum(z["lens"])])
    scores = z["scores"]
    clips = []
    for k, p in enumerate(z["paths"]):
        r = meta[str(p)]
        if r["split"] != split:
            continue
        seq = scores[offs[k]:offs[k + 1]]
        cs = np.vstack([np.zeros((1, seq.shape[1]), np.float32), np.cumsum(seq, axis=0)])
        idx = np.arange(len(seq))
        lo = np.maximum(0, idx - POOL + 1)
        pooled = (cs[idx + 1] - cs[lo]) / (idx + 1 - lo)[:, None]
        clips.append(dict(prob=head_fn(pooled), target=int(r["target"]), stage=r["stage"], gender=r["gender"],
                          ev=(float(r["event_start"]), float(r["event_end"]))))
    return clips


def judge(c, thr, K):
    p = c["prob"] >= thr
    run, alarms = 0, []
    for i, v in enumerate(p):
        run = run + 1 if v else 0
        if run >= K:
            alarms.append(i)
    inside = [i for i in alarms if i * HOP / SR < c["ev"][1] and (i * HOP + W) / SR > c["ev"][0]]
    return len(alarms) > 0, len(inside) > 0, len(alarms) > len(inside)


def metrics(clips, thr, K):
    sc = [c for c in clips if c["target"] == 1]
    nm = [c for c in clips if c["target"] == 0]
    det = [judge(c, thr, K) for c in sc]
    tp = sum(d[1] for d in det)
    fp = sum(judge(c, thr, K)[0] for c in nm)
    out = dict(n_scream=len(sc), n_normal=len(nm), tp=tp, recall=100 * tp / len(sc),
               outside_only=sum(d[0] and not d[1] for d in det), outside_any=sum(d[2] for d in det), fp=fp)
    if nm:
        prec = tp / (tp + fp) if tp + fp else 0
        out.update(precision=100 * prec, f1=2 * prec * (tp / len(sc)) / (prec + tp / len(sc)) if tp else 0)
    for key, vals in (("stage", ("1", "2", "3")), ("gender", ("남자", "여자"))):
        for v in vals:
            g = [d for c, d in zip(sc, det) if c[key] == v]
            out[f"recall_{v}"] = 100 * sum(d[1] for d in g) / len(g)
            out[f"n_{v}"] = len(g)
    return out


def head_int8_fn():
    """INT8 head(TFLite)로 확률 계산 — C3 + head INT8 변형용."""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_content=(BASE / "models" / "head_int8.tflite").read_bytes(), num_threads=4)
    it.allocate_tensors()
    I, O = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]

    def fn(x):
        out = np.empty(len(x), np.float32)
        for i, v in enumerate(x.astype(np.float32)):
            it.set_tensor(I, v[None]); it.invoke(); out[i] = it.get_tensor(O)[0, 0]
        return out
    return fn


def main():
    # ---- 개발셋에서 임계값 · K 선정 (기준선 A = FP32) ----
    dev = load("fp32", "dev")
    grid = []
    for K in (1, 2, 3):
        for thr in np.round(np.arange(0.50, 0.96, 0.05), 2).tolist() + [0.97, 0.99]:
            m = metrics(dev, thr, K)
            grid.append(dict(thr=thr, K=K, **m))
    best = max(grid, key=lambda g: (round(g["f1"], 4), -g["K"], g["thr"]))
    thr, K = best["thr"], best["K"]
    print(f"선정 : 임계값 {thr} · 연속 {K}창 (개발 F1 {best['f1']:.3f})")
    for g in sorted(grid, key=lambda g: -g["f1"])[:8]:
        print(f"   thr {g['thr']:.2f} K {g['K']} : R {g['recall']:.1f} P {g['precision']:.1f} F1 {g['f1']:.3f} FP {g['fp']}")

    res = dict(rule=dict(pool=POOL, thr=thr, K=K), grid=grid, results={})
    KINDS = [k for k in ("fp32", "fp16", "dint8", "stock", "c3s", "c3w", "c3l", "c3lw", "c3m1", "c3m2", "c3m3", "c3a16")
             if (BASE / "cache" / f"scores_{k}_dev_test.npz").exists() or k == "fp32"]
    if (BASE / "models" / "head_int8.tflite").exists():
        KINDS.append("c3l_hq")
    for kind in KINDS:
        res["results"][kind] = {}
        for split in ("dev", "test"):
            clips = load("c3l", split, head_int8_fn()) if kind == "c3l_hq" else load(kind, split)
            m = metrics(clips, thr, K)
            res["results"][kind][split] = m
            print(f"[{kind:5s} {split:4s}] R {m['recall']:.1f} ({m['tp']}/{m['n_scream']}) P {m['precision']:.1f} F1 {m['f1']:.3f} "
                  f"FP {m['fp']}/{m['n_normal']} | 단계 {m['recall_1']:.1f}/{m['recall_2']:.1f}/{m['recall_3']:.1f} "
                  f"| 남 {m['recall_남자']:.1f} 여 {m['recall_여자']:.1f} | 구간 밖만 {m['outside_only']} · 구간 밖 경보 포함 {m['outside_any']}")
    json.dump(res, open(BASE / "results" / "accuracy.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
