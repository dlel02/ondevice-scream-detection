"""A23 기기 정확도 집계 → results/a23/accuracy_device.json
기기에서 계산한 시험셋 750개의 창별 비명 확률(13_a23_measure.py eval)을 PC 평가(06_evaluate.py)와 같은 judge · metrics로 집계하고,
같은 모델의 PC 결과(accuracy.json)와 창 단위 · 클립 단위로 비교한다.
사용: python 16_a23_accuracy.py [h2]   (requirements.txt 환경, h2 = head v2 · 결과 accuracy_device_h2.json)"""
import csv, importlib.util, io, json, sys, pathlib
import numpy as np

# 표준 출력 UTF-8 설정은 06_evaluate.py를 불러올 때 적용된다(여기서 한 번 더 감싸면 스트림이 닫힘)
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
D = BASE / "results" / "a23"
PC_KIND = {"B": "fp32", "C1": "fp16", "C2": "dint8", "C3M3": "c3m3", "C3A16": "c3a16", "C4": "c4"}

spec = importlib.util.spec_from_file_location("ev", BASE / "06_evaluate.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
H2 = len(sys.argv) > 1 and sys.argv[1] == "h2"
TAG = "h2" if H2 else ""
if H2:
    _w = np.load(BASE / "models" / "head_v2_fp32_weights.npz"); _W = [_w[f"arr_{i}"] for i in range(6)]

    def HEAD(x):
        h = np.maximum(x @ _W[0] + _W[1], 0)
        h = np.maximum(h @ _W[2] + _W[3], 0)
        return 1 / (1 + np.exp(-(h @ _W[4] + _W[5])))[:, 0]
else:
    HEAD = ev.head
acc = json.load(open(BASE / "results" / ("accuracy_v2.json" if H2 else "accuracy.json"), encoding="utf-8"))
thr, K = acc["rule"]["thr"], acc["rule"]["K"]
src = {r["file"]: r["src_path"] for r in csv.DictReader(open(APP / "devdata" / "eval_labels.csv", encoding="utf-8"))}

out = dict(rule=acc["rule"], variants={})
for v, kind in PC_KIND.items():
    fs = sorted(D.glob(f"eval_{v}{TAG}_*.csv"))
    if not fs:
        continue
    dev_prob = {}
    for r in csv.DictReader(open(fs[-1], encoding="utf-8")):
        p = np.array([float(x) for x in r["probs"].split(";")]) if r["probs"] else np.zeros(0)
        assert len(p) == int(r["n_windows"])
        dev_prob[src[r["file"]]] = p
    clips = []
    for path, p in dev_prob.items():
        m = ev.meta[path]
        clips.append(dict(prob=p, target=int(m["target"]), stage=m["stage"], gender=m["gender"],
                          ev=(float(m["event_start"]), float(m["event_end"])), path=path))
    md = ev.metrics(clips, thr, K)

    # PC 같은 모델의 창별 확률 (06과 같은 load)
    pc = ev.load(kind, "test", HEAD)
    pc_paths = [str(p) for p in np.load(BASE / "cache" / (f"scores_{kind}_test.npz" if (BASE / "cache" / f"scores_{kind}_test.npz").exists()
                                                          else f"scores_{kind}_dev_test.npz"))["paths"] if ev.meta[str(p)]["split"] == "test"]
    pc_prob = {p: c["prob"] for p, c in zip(pc_paths, pc)}
    d_all, agree, clip_same, nwin_mismatch = [], [], 0, 0
    for c in clips:
        q = pc_prob[c["path"]]
        if len(q) != len(c["prob"]):
            nwin_mismatch += 1; continue
        d_all.append(np.abs(q - c["prob"])); agree.append((q >= thr) == (c["prob"] >= thr))
        clip_same += ev.judge(dict(c, prob=q), thr, K) == ev.judge(c, thr, K)
    d_all, agree = np.concatenate(d_all), np.concatenate(agree)
    cmp = dict(windows=int(len(d_all)), max_abs_diff=float(d_all.max()), mean_abs_diff=float(d_all.mean()),
               window_decision_agree_pct=float(agree.mean() * 100), clip_outcome_same=int(clip_same), clips=len(clips),
               nwin_mismatch=nwin_mismatch)
    p = (acc["results"][kind]["test"] if kind in acc["results"]          # C4는 23_c4_qat.py 결과에서 읽음
         else json.load(open(BASE / "results" / "c4_qat.json", encoding="utf-8"))["results"][kind]["test"])
    out["variants"][v] = dict(device=md, pc=p, device_vs_pc=cmp, file=fs[-1].name)
    print(f"[{v}] 기기  R {md['recall']:.1f} · P {md['precision']:.1f} · F1 {md['f1']:.3f} · 오경보 {md['fp']}/{md['n_normal']} · "
          f"단계 {md['recall_1']:.1f}/{md['recall_2']:.1f}/{md['recall_3']:.1f} · 구간 밖만 {md['outside_only']}")
    print(f"[{v}] PC    R {p['recall']:.1f} · P {p['precision']:.1f} · F1 {p['f1']:.3f} · 오경보 {p['fp']}/{p['n_normal']} · "
          f"단계 {p['recall_1']:.1f}/{p['recall_2']:.1f}/{p['recall_3']:.1f} · 구간 밖만 {p['outside_only']}")
    print(f"[{v}] 창 {cmp['windows']}개 확률 차 최대 {cmp['max_abs_diff']:.4f} · 평균 {cmp['mean_abs_diff']:.5f} · "
          f"창 판정 일치 {cmp['window_decision_agree_pct']:.2f} % · 클립 결과 같음 {cmp['clip_outcome_same']}/{cmp['clips']}")
(D / f"accuracy_device{'_h2' if H2 else ''}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
