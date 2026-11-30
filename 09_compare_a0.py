"""head 전이학습 전/후 비교 — A0(사전학습 YAMNet 'Screaming' 점수 단독) vs 기준선 A(YAMNet + head).
두 모델 모두 같은 분할 · 같은 판정 방식으로 평가한다.
- 판정 : 창 점수 2창 평균 → 임계값 이상인 창이 연속 K개면 경보, 경보 창이 비명 구간과 겹치면 감지
- 임계값 · K는 각 모델의 개발셋에서 F1 최대로 선정(A0는 점수 범위가 달라 낮은 임계값까지 탐색)"""
import csv, io, json, sys, pathlib
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
SR, W, HOP, POOL, SCREAM = 16000, 15600, 7800, 2, 11
meta = {r["path"]: r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig"))}


def load(split):
    z = np.load(BASE / "cache" / f"scores_fp32_{split}.npz")
    offs = np.concatenate([[0], np.cumsum(z["lens"])])
    sc = z["scores"]
    clips = []
    for k, p in enumerate(z["paths"]):
        r = meta[str(p)]
        s = sc[offs[k]:offs[k + 1], SCREAM]
        pooled = s.copy(); pooled[1:] = (s[1:] + s[:-1]) / 2
        clips.append(dict(prob=pooled, target=int(r["target"]), stage=r["stage"], gender=r["gender"],
                          ev=(float(r["event_start"]), float(r["event_end"]))))
    return clips


def judge(c, thr, K):
    run, alarms = 0, []
    for i, v in enumerate(c["prob"] >= thr):
        run = run + 1 if v else 0
        if run >= K:
            alarms.append(i)
    inside = [i for i in alarms if i * HOP / SR < c["ev"][1] and (i * HOP + W) / SR > c["ev"][0]]
    return len(alarms) > 0, len(inside) > 0


def metrics(clips, thr, K):
    sc = [c for c in clips if c["target"] == 1]
    nm = [c for c in clips if c["target"] == 0]
    det = [judge(c, thr, K) for c in sc]
    tp = sum(d[1] for d in det)
    fp = sum(judge(c, thr, K)[0] for c in nm)
    rec = tp / len(sc); prec = tp / (tp + fp) if tp + fp else 0
    out = dict(tp=tp, n_scream=len(sc), fp=fp, n_normal=len(nm), recall=100 * rec, precision=100 * prec,
               f1=2 * prec * rec / (prec + rec) if tp else 0, outside_only=sum(d[0] and not d[1] for d in det))
    for key, vals in (("stage", ("1", "2", "3")), ("gender", ("남자", "여자"))):
        for v in vals:
            g = [d for c, d in zip(sc, det) if c[key] == v]
            out[f"recall_{v}"] = 100 * sum(d[1] for d in g) / len(g)
    return out


dev, test = load("dev"), load("test")
thrs = np.unique(np.round(np.concatenate([10 ** np.arange(-5, -1, 0.125), np.arange(0.1, 0.96, 0.05)]), 7))   # 1e-5 ~ 0.95 (로그 간격)
grid = [dict(thr=float(t), K=K, **metrics(dev, t, K)) for K in (1, 2, 3) for t in thrs]
best = max(grid, key=lambda g: (round(g["f1"], 4), -g["K"], g["thr"]))
a0_test = metrics(test, best["thr"], best["K"])
a0_same = metrics(test, 0.85, 3)              # 기준선 A와 같은 규칙을 그대로 적용한 경우(참고)
dev_scr = np.concatenate([c["prob"] for c in dev if c["target"] == 1])
print(f"A0 개발셋 선정 : 임계값 {best['thr']:.2e} · 연속 {best['K']}창 (개발 F1 {best['f1']:.3f}, R {best['recall']:.1f} P {best['precision']:.1f})")
print(f"A0 시험셋 : R {a0_test['recall']:.1f} P {a0_test['precision']:.1f} F1 {a0_test['f1']:.3f} FP {a0_test['fp']} | "
      f"단계 {a0_test['recall_1']:.1f}/{a0_test['recall_2']:.1f}/{a0_test['recall_3']:.1f} | 남 {a0_test['recall_남자']:.1f} 여 {a0_test['recall_여자']:.1f} | 구간 밖만 {a0_test['outside_only']}")
print(f"A0 (규칙 0.85 · 3창 그대로) : R {a0_same['recall']:.1f} FP {a0_same['fp']}")
print(f"개발셋 비명 클립 창의 Screaming 점수(2창 평균) 중앙값 {np.median(dev_scr):.4f} · 상위 5 % {np.percentile(dev_scr, 95):.4f}")
json.dump(dict(rule=dict(thr=best["thr"], K=best["K"]), dev=best, test=a0_test, test_same_rule=a0_same,
               dev_scream_median=float(np.median(dev_scr)), dev_scream_p95=float(np.percentile(dev_scr, 95))),
          open(BASE / "results" / "a0_compare.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
