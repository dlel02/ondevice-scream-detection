"""head v2 정확도 평가 → results/accuracy_v2.json (06_evaluate.py와 같은 판정 · 선정 규칙, head만 v2)
- 개발셋(FP32 점수)에서 임계값 · K를 F1 최대로 다시 선정하고 모든 실험군(같은 YAMNet 점수 캐시)에 같은 값을 적용
- 기존 결과(results/accuracy.json, head v1)는 그대로 두고 비교만 출력
사용: python 21_evaluate_v2.py   (requirements.txt 환경)"""
import importlib.util, json, pathlib
import numpy as np

# 표준 출력 UTF-8 설정은 06_evaluate.py를 불러올 때 적용된다
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
spec = importlib.util.spec_from_file_location("ev", BASE / "06_evaluate.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)


def head_fn_from(path):
    hw = np.load(path); Wt = [hw[f"arr_{i}"] for i in range(6)]

    def f(x):
        h = np.maximum(x @ Wt[0] + Wt[1], 0)
        h = np.maximum(h @ Wt[2] + Wt[3], 0)
        return 1 / (1 + np.exp(-(h @ Wt[4] + Wt[5])))[:, 0]
    return f


HEAD_V2 = head_fn_from(BASE / "models" / "head_v2_fp32_weights.npz")

if __name__ == "__main__":
    dev = ev.load("fp32", "dev", HEAD_V2)
    grid = []
    for K in (1, 2, 3):
        for thr in np.round(np.arange(0.50, 0.96, 0.05), 2).tolist() + [0.97, 0.99]:
            grid.append(dict(thr=thr, K=K, **ev.metrics(dev, thr, K)))
    best = max(grid, key=lambda g: (round(g["f1"], 4), -g["K"], g["thr"]))
    thr, K = best["thr"], best["K"]
    print(f"[head v2] 선정 : 임계값 {thr} · 연속 {K}창 (개발 F1 {best['f1']:.3f})")
    for g in sorted(grid, key=lambda g: -g["f1"])[:6]:
        print(f"   thr {g['thr']:.2f} K {g['K']} : R {g['recall']:.1f} P {g['precision']:.1f} F1 {g['f1']:.3f} FP {g['fp']}")

    v1 = json.load(open(BASE / "results" / "accuracy.json", encoding="utf-8"))
    res = dict(head="head_v2_fp32", rule=dict(pool=ev.POOL, thr=thr, K=K), grid=grid, results={})
    KINDS = [k for k in ("fp32", "fp16", "dint8", "c3m3", "c3a16") if k == "fp32" or (BASE / "cache" / f"scores_{k}_dev_test.npz").exists()]
    for kind in KINDS:
        res["results"][kind] = {}
        for split in ("dev", "test"):
            m = ev.metrics(ev.load(kind, split, HEAD_V2), thr, K)
            res["results"][kind][split] = m
        m, o = res["results"][kind]["test"], v1["results"][kind]["test"]
        print(f"[{kind:5s} 시험] v2 R {m['recall']:.1f} P {m['precision']:.1f} F1 {m['f1']:.3f} FP {m['fp']}/{m['n_normal']} "
              f"단계 {m['recall_1']:.1f}/{m['recall_2']:.1f}/{m['recall_3']:.1f} 남 {m['recall_남자']:.1f} 여 {m['recall_여자']:.1f} 구간 밖만 {m['outside_only']}"
              f"  | v1 R {o['recall']:.1f} P {o['precision']:.1f} F1 {o['f1']:.3f} FP {o['fp']} 단계 {o['recall_1']:.1f}/{o['recall_2']:.1f}/{o['recall_3']:.1f}")
    json.dump(res, open(BASE / "results" / "accuracy_v2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
