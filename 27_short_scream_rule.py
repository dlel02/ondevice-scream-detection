"""짧은 비명용 보조 규칙 시험.
최종 경보 = 기존 규칙(2창 평균 확률 ≥ 0.85 가 연속 3창) 또는 보조 규칙. 보조 규칙 후보 4종 :
  P1 : 2창 평균 확률(앱이 이미 계산하는 값) 한 창 ≥ T        U1 : 한 창 확률(2창 평균 안 함) 한 창 ≥ T
  P2 : 2창 평균 확률 연속 2창 ≥ T                            U2 : 한 창 확률 연속 2창 ≥ T
T 선정(개발셋만 사용, 기존 프로토콜처럼 B 기준으로 정해 모든 실험군에 같은 값) :
  기준선 B의 개발셋 정상 250개 오경보 증가가 2건(0.8 %p) 이내인 가장 낮은 T. 짧은 비명 · 시험셋 · 스트림은 선정에 쓰지 않음.
평가 : 짧은 비명 합성 117개(26번) 감지율, 시험셋(비명 500 · 정상 250) 재현율 · 오경보, 1시간 정상 스트림 FA/h(18번과 같은 집계 :
       경보 시작 시점마다 1회, 직전 경보 뒤 5 s 안은 세지 않음). 실험군 B · C2 · C4(head v1).
산출 : results/short_rule.json, cache/fah_prob1_<kind>_stream_<noise|mix>.npy(스트림 한 창 확률)
사용 : python 27_short_scream_rule.py   (requirements.txt 환경)"""
import csv, io, json, sys, pathlib
import numpy as np
import tensorflow as tf
from scipy.io import wavfile

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
SR, W, HOP, POOL, THR, K, REFR = 16000, 15600, 7800, 2, 0.85, 3, 5.0
GRID = [0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999]
FAMILIES = {"P1": ("pooled", 1), "U1": ("single", 1), "P2": ("pooled", 2), "U2": ("single", 2)}
FP_BUDGET = 2
KINDS = {"B": "fp32", "C2": "dint8", "C4": "c4"}
SPLIT_MODELS = {"c4": "c4_backbone_logit_qat"}

hw = np.load(BASE / "models" / "head_fp32_weights.npz"); Wt = [hw[f"arr_{i}"] for i in range(6)]


def head(x):
    h = np.maximum(x @ Wt[0] + Wt[1], 0); h = np.maximum(h @ Wt[2] + Wt[3], 0)
    return (1 / (1 + np.exp(-np.clip(h @ Wt[4] + Wt[5], -60, 60))))[:, 0]


def both(sc):
    """창 점수(521) → (2창 평균 확률, 한 창 확률)"""
    pooled = sc.copy(); pooled[1:] = (sc[1:] + sc[:-1]) / 2
    return head(pooled), head(sc)


# ---------------------------------------------------------------- 데이터 : 개발 · 시험(캐시), 짧은 비명(합성 wav), 스트림
meta = {r["path"]: r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig"))}


def cached(kind, split):
    f = BASE / "cache" / f"scores_{kind}_{split}.npz"
    z = np.load(f if f.exists() else BASE / "cache" / f"scores_{kind}_dev_test.npz")
    offs = np.concatenate([[0], np.cumsum(z["lens"])])
    allsc = z["scores"]                       # npz는 접근할 때마다 압축을 다시 풀므로 한 번만 읽음
    out = []
    for k, p in enumerate(z["paths"]):
        r = meta[str(p)]
        if r["split"] != split:
            continue
        pp, p1 = both(allsc[offs[k]:offs[k + 1]].astype(np.float32))
        out.append(dict(pooled=pp, single=p1, target=int(r["target"]), stage=r["stage"], ev=(float(r["event_start"]), float(r["event_end"]))))
    return out


def interp(name):
    it = tf.lite.Interpreter(model_content=(BASE / "models" / f"{name}.tflite").read_bytes(), num_threads=4); it.allocate_tensors()
    return it, it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]


MODELS = {kind: [interp(n) for n in (["c3_frontend_fp32", SPLIT_MODELS[kind]] if kind in SPLIT_MODELS else [f"yamnet_{kind}"])]
          for kind in KINDS.values()}


def window_scores(y, kind):
    if len(y) < W:
        y = np.pad(y, (0, W - len(y)))
    sc = []
    for s in range(0, len(y) - W + 1, HOP):
        x = y[s:s + W]
        for it, I, O in MODELS[kind]:
            it.set_tensor(I, np.ascontiguousarray(x)); it.invoke(); x = it.get_tensor(O)
        sc.append(1 / (1 + np.exp(-x[0])) if kind in SPLIT_MODELS else x[0].copy())
    return np.asarray(sc, np.float32)


short_lab = list(csv.DictReader(open(BASE / "data" / "직접녹음_비명_합성" / "labels.csv", encoding="utf-8-sig")))


def short_clips(kind):
    out = []
    for r in short_lab:
        sr, d = wavfile.read(BASE / r["audio_path"])
        pp, p1 = both(window_scores(d.astype(np.float32) / 32768.0, kind))
        out.append(dict(pooled=pp, single=p1, target=1, stage=r["stage"], source=r["source"],
                        ev=(float(r["event_start_sec"]), float(r["event_end_sec"]))))
    return out


S = BASE / "data" / "정상스트림"
hours = json.load(open(S / "info.json", encoding="utf-8"))["duration_s"] / 3600


def stream_probs(kind, st):
    fp, f1 = BASE / "cache" / f"fah_prob_{kind}_stream_{st}.npy", BASE / "cache" / f"fah_prob1_{kind}_stream_{st}.npy"
    if not f1.exists():
        sr, d = wavfile.read(S / f"stream_{st}.wav")
        pp, p1 = both(window_scores(d.astype(np.float32) / 32768.0, kind))
        ref = np.load(fp)          # 18번은 float32 누적합으로 평균을 내 1시간 스트림에서 최대 ~4e-4 반올림 차가 남 → 기존 FA/h와 맞추려고 캐시값을 씀
        diff, flips = float(np.abs(pp - ref).max()), int(((pp >= THR) != (ref >= THR)).sum())
        print(f"  {kind} {st} : 2창 평균 확률 18번 캐시 대비 최대 차 {diff:.1e}, 0.85 판정이 달라지는 창 {flips}개")
        assert diff < 2e-3, diff
        np.save(f1, p1.astype(np.float64))
    return dict(pooled=np.load(fp), single=np.load(f1))


# ---------------------------------------------------------------- 판정
def runs_ge(p, thr, m):
    """연속 m창이 thr 이상인 창 번호(조건을 만족하는 모든 창)와, 묶음이 처음 m에 닿은 창 번호(경보 시작)."""
    run, hit, start = 0, [], []
    for i, v in enumerate(p >= thr):
        run = run + 1 if v else 0
        if run >= m:
            hit.append(i)
        if run == m:
            start.append(i)
    return hit, start


def clip_alarm(c, rule):
    hit, _ = runs_ge(c["pooled"], THR, K)
    if rule:
        src, m, t = rule
        hit = sorted(set(hit) | set(runs_ge(c[src], t, m)[0]))
    inside = [i for i in hit if i * HOP / SR < c["ev"][1] and (i * HOP + W) / SR > c["ev"][0]]
    return bool(hit), bool(inside)


def clip_metrics(clips, rule):
    sc = [c for c in clips if c["target"] == 1]; nm = [c for c in clips if c["target"] == 0]
    det = [clip_alarm(c, rule)[1] for c in sc]
    r = dict(recall=round(100 * np.mean(det), 1) if sc else None, fp=sum(clip_alarm(c, rule)[0] for c in nm), n_normal=len(nm))
    for st in ("1", "2", "3"):
        d = [x for x, c in zip(det, sc) if str(c["stage"]) == st]
        if d:
            r[f"stage{st}"] = round(100 * np.mean(d), 1)
    return r


def fah(sp, rule):
    _, starts = runs_ge(sp["pooled"], THR, K)
    if rule:
        src, m, t = rule
        starts = sorted(set(starts) | set(runs_ge(sp[src], t, m)[1]))
    n, last = 0, -1e9
    for i in starts:
        t_ = (i * HOP + W) / SR
        if t_ - last > REFR:
            n += 1; last = t_
    return round(n / hours, 1)


# ---------------------------------------------------------------- 실행
data = {}
for g, kind in KINDS.items():
    data[g] = dict(dev=cached(kind, "dev"), test=cached(kind, "test"), short=short_clips(kind),
                   stream={st: stream_probs(kind, st) for st in ("noise", "mix")})
    print(f"{g} 점수 준비 (개발 {len(data[g]['dev'])} · 시험 {len(data[g]['test'])} · 짧은 비명 {len(data[g]['short'])} · 스트림 2)")

# 기존 결과 재현 확인(보조 규칙 없음)
acc = json.load(open(BASE / "results" / "accuracy.json", encoding="utf-8"))["results"]
c4q = json.load(open(BASE / "results" / "c4_qat.json", encoding="utf-8"))["results"]
for g, kind in KINDS.items():
    ref = acc[kind]["test"] if kind in acc else c4q["c4"]["test"]
    m = clip_metrics(data[g]["test"], None)
    assert abs(m["recall"] - round(ref["recall"], 1)) < 0.05 and m["fp"] == ref["fp"], (g, m, ref["recall"], ref["fp"])

grid = {}
for fam, (src, m) in FAMILIES.items():
    grid[fam] = []
    for t in GRID:
        rule = (src, m, t)
        row = dict(T=t, dev_B=clip_metrics(data["B"]["dev"], rule), dev_C4=clip_metrics(data["C4"]["dev"], rule))
        for g in KINDS:
            row[g] = dict(short=clip_metrics(data[g]["short"], rule)["recall"], test=clip_metrics(data[g]["test"], rule),
                          fah_noise=fah(data[g]["stream"]["noise"], rule), fah_mix=fah(data[g]["stream"]["mix"], rule))
        grid[fam].append(row)

base = {g: dict(short=clip_metrics(data[g]["short"], None)["recall"], test=clip_metrics(data[g]["test"], None),
                dev=clip_metrics(data[g]["dev"], None), fah_noise=fah(data[g]["stream"]["noise"], None),
                fah_mix=fah(data[g]["stream"]["mix"], None)) for g in KINDS}
base_fp = base["B"]["dev"]["fp"]
chosen = {}
for fam, rows in grid.items():
    ok = [r for r in rows if r["dev_B"]["fp"] - base_fp <= FP_BUDGET]
    chosen[fam] = min(ok, key=lambda r: r["T"]) if ok else None

json.dump(dict(rule=dict(pool=POOL, thr=THR, K=K, refractory_s=REFR), families={k: dict(source=v[0], m=v[1]) for k, v in FAMILIES.items()},
               selection=dict(by="B 개발셋 정상 오경보 증가 ≤ %d건 중 가장 낮은 T" % FP_BUDGET, base_dev_fp_B=base_fp),
               base=base, chosen=chosen, grid=grid), open(BASE / "results" / "short_rule.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

print(f"\n기존 규칙만 (0.85 · 연속 3창) — 개발셋 정상 오경보 B {base_fp}/250")
for g in KINDS:
    b = base[g]
    print(f"  {g:3s} 짧은 비명 {b['short']:5.1f} | 시험 재현율 {b['test']['recall']} 오경보 {b['test']['fp']}/250 | FA/h 소음 {b['fah_noise']} 혼합 {b['fah_mix']}")
for fam, r in chosen.items():
    if r is None:
        print(f"\n[{fam}] 예산 안의 T 없음"); continue
    print(f"\n[{fam}] T = {r['T']} (개발셋 B 오경보 {r['dev_B']['fp']} · 재현율 {r['dev_B']['recall']} / "
          f"C4 오경보 {r['dev_C4']['fp']} · 재현율 {r['dev_C4']['recall']}, 기존 규칙 C4 오경보 {base['C4']['dev']['fp']} · 재현율 {base['C4']['dev']['recall']})")
    for g in KINDS:
        x = r[g]
        print(f"  {g:3s} 짧은 비명 {x['short']:5.1f} | 시험 재현율 {x['test']['recall']} (단계 {x['test']['stage1']}/{x['test']['stage2']}/{x['test']['stage3']}) "
              f"오경보 {x['test']['fp']}/250 | FA/h 소음 {x['fah_noise']} 혼합 {x['fah_mix']}")
print("\n격자(B) : 군 T | 개발 오경보 | 짧은 비명 | 시험 재현율·오경보 | FA/h 소음·혼합")
for fam, rows in grid.items():
    for r in rows:
        x = r["B"]
        print(f"  {fam} {r['T']:<6} | {r['dev_B']['fp']:3d} | {x['short']:5.1f} | {x['test']['recall']:5.1f} {x['test']['fp']:3d} | {x['fah_noise']:6.1f} {x['fah_mix']:6.1f}")
