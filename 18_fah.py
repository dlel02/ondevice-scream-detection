"""FA/h(시간당 오경보) 집계 → results/fah.json · results/fah_events.csv
- 입력 : 17_fah_stream.py가 만든 1시간 정상 스트림 2개(stream_noise = 소음만, stream_mix = 같은 소음 + 시험셋 정상 음성 250개)
- 기기 : 13_a23_measure.py stream B C2 가 회수한 창별 비명 확률(results/a23/stream_<V>_*.csv)
- PC   : 같은 스트림을 같은 TFLite 모델 · 판정 규칙으로 계산(대조용)
- 경보 1회 : 비명 확률 ≥ 임계값인 창이 연속 K개가 된 순간. 한 번 이어진 묶음은 길어도 1회,
  직전 경보 뒤 REFR_S(5 s) 안에 다시 생긴 경보는 세지 않는다. 민감도로 0 s(묶음 수) · 10 s도 함께 기록
- 오경보 위치 : 판정에 쓰인 창(연속 K창 + 2창 평균)이 삽입 음성과 겹치면 '음성 구간', 아니면 '소음 구간'
사용: python 18_fah.py [h2]   (requirements.txt 환경, h2 = head v2 · 결과 fah_h2.json / fah_events_h2.csv)"""
import csv, importlib.util, json, pathlib, sys
import numpy as np
import tensorflow as tf
from scipy.io import wavfile

# 표준 출력 UTF-8 설정은 06_evaluate.py를 불러올 때 적용된다
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
S = BASE / "data" / "정상스트림"
A23 = BASE / "results" / "a23"
spec = importlib.util.spec_from_file_location("ev", BASE / "06_evaluate.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
H2 = len(sys.argv) > 1 and sys.argv[1] == "h2"
TAG = "h2" if H2 else ""
if H2:                     # 21_evaluate_v2.py를 불러오면 06이 한 번 더 실행돼 표준 출력이 닫히므로 가중치를 직접 읽는다
    _w = np.load(BASE / "models" / "head_v2_fp32_weights.npz"); _W = [_w[f"arr_{i}"] for i in range(6)]

    def HEAD(x):
        h = np.maximum(x @ _W[0] + _W[1], 0)
        h = np.maximum(h @ _W[2] + _W[3], 0)
        return 1 / (1 + np.exp(-(h @ _W[4] + _W[5])))[:, 0]
    acc = json.load(open(BASE / "results" / "accuracy_v2.json", encoding="utf-8"))
else:
    HEAD = ev.head
    acc = json.load(open(BASE / "results" / "accuracy.json", encoding="utf-8"))
THR, K = acc["rule"]["thr"], acc["rule"]["K"]
SR, W, HOP, POOL = ev.SR, ev.W, ev.HOP, ev.POOL
REFR_S, REFR_ALT = 5.0, (0.0, 10.0)
STREAMS = {"noise": "stream_noise.wav", "mix": "stream_mix.wav"}
VARIANTS = ({"B": "fp32", "C2": "dint8"} if H2 else
            {"B": "fp32", "C1": "fp16", "C2": "dint8", "C3M3": "c3m3", "C4": "c4"})   # C4는 head v1로만 측정, C1 · C3M3은 12/8 추가
SPLIT_MODELS = {"c4": "c4_backbone_logit_qat", "c3m3": "c3_backbone_logit_m3"}      # 전처리 분리형 : c3_frontend_fp32 → 본체(logit) → 시그모이드
info = json.load(open(S / "info.json", encoding="utf-8"))
hours = info["duration_s"] / 3600
voices = list(csv.DictReader(open(S / "voice_events.csv", encoding="utf-8-sig")))
beds = list(csv.DictReader(open(S / "bed_files.csv", encoding="utf-8-sig")))


def pc_probs(kind, wav):
    """PC : 스트림 전체를 창 단위로 YAMNet → 2창 평균 → head (06_evaluate.py · 앱과 같은 경로). 결과는 cache에 저장."""
    f = BASE / "cache" / f"fah_prob_{kind}{TAG}_{pathlib.Path(wav).stem}.npy"
    if f.exists():
        return np.load(f)
    sr, d = wavfile.read(S / wav)
    y = d.astype(np.float32) / 32768.0
    names = ["c3_frontend_fp32", SPLIT_MODELS[kind]] if kind in SPLIT_MODELS else [f"yamnet_{kind}"]
    its = []
    for n in names:
        it = tf.lite.Interpreter(model_content=(BASE / "models" / f"{n}.tflite").read_bytes(), num_threads=4)
        it.allocate_tensors(); its.append((it, it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]))
    sc = []
    for s in range(0, len(y) - W + 1, HOP):
        x = y[s:s + W]
        for it, I, O in its:
            it.set_tensor(I, x); it.invoke(); x = it.get_tensor(O)
        sc.append(1 / (1 + np.exp(-x[0])) if kind in SPLIT_MODELS else x[0].copy())
    sc = np.asarray(sc, np.float32)
    cs = np.vstack([np.zeros((1, sc.shape[1]), np.float32), np.cumsum(sc, axis=0)])
    idx = np.arange(len(sc)); lo = np.maximum(0, idx - POOL + 1)
    p = HEAD((cs[idx + 1] - cs[lo]) / (idx + 1 - lo)[:, None]).astype(np.float64)
    np.save(f, p)
    return p


def dev_probs(variant):
    fs = sorted(A23.glob(f"stream_{variant}{TAG}_*.csv"))
    if not fs:
        return None, None
    out = {}
    for r in csv.DictReader(open(fs[-1], encoding="utf-8")):
        p = np.array([float(x) for x in r["probs"].split(";")])
        assert len(p) == int(r["n_windows"])
        out[r["file"]] = p
    return out, fs[-1].name


def alarms(p, refr):
    """경보 창 번호 목록 : 연속 K창이 된 순간(묶음당 1회), 직전 경보 뒤 refr 초 안이면 세지 않음."""
    run, last, out = 0, -1e9, []
    for i, a in enumerate(p >= THR):
        run = run + 1 if a else 0
        if run == K:
            t = (i * HOP + W) / SR
            if t - last > refr:
                out.append(i); last = t
    return out


def locate(i, stream):
    """경보 i의 근거 구간(연속 K창 + 2창 평균에 쓰인 창)과 겹치는 삽입 음성, 없으면 바닥 소음 파일 위치."""
    a, b = max(0, i - K - POOL + 2) * HOP / SR, (i * HOP + W) / SR
    if stream == "mix":
        for v in voices:
            if a < float(v["end_s"]) and b > float(v["start_s"]):
                return dict(part="음성 구간", voice=int(v["idx"]), stage=v["stage"], snr_db=float(v["target_snr_db"]), test_clip=v["test_clip"])
    t = (i * HOP + W) / SR
    bf = next((x for x in beds if float(x["start_s"]) <= t < float(x["end_s"])), beds[-1])
    return dict(part="소음 구간", bed_file=bf["file"], offset_s=round(t - float(bf["start_s"]), 2))


def summarize(p, stream):
    al = alarms(p, REFR_S)
    loc = [dict(window=i, t_s=round((i * HOP + W) / SR, 2), prob=round(float(p[i]), 4), **locate(i, stream)) for i in al]
    r = dict(windows=len(p), alarms=len(al), fa_per_h=len(al) / hours,
             alarms_refr={f"{x:g}s": len(alarms(p, x)) for x in REFR_ALT},
             window_above_thr=int((p >= THR).sum()),
             in_voice=sum(l["part"] == "음성 구간" for l in loc), in_noise=sum(l["part"] == "소음 구간" for l in loc), events=loc)
    # 소음 단계별(스트림 20분 × 1 · 2 · 3단계 구간) FA/h — 경보 시각이 속한 구간으로 집계 (12/8 추가)
    r["by_stage"] = {}
    for z in info["zones"]:
        n = sum(float(z["start_s"]) <= l["t_s"] < float(z["end_s"]) for l in loc)
        r["by_stage"][str(z["stage"])] = dict(alarms=n, fa_per_h=n / ((float(z["end_s"]) - float(z["start_s"])) / 3600))
    if stream == "mix":
        hit = {l["voice"] for l in loc if "voice" in l}
        r["voices_alarmed"] = len(hit)
        r["voices_alarmed_by_stage"] = {s: len({v for v in hit if voices[v - 1]["stage"] == s}) for s in ("1", "2", "3")}
    return r


# 시험셋 정상 250개에서 같은 음성이 오경보였는지(PC 기준) — 스트림 결과와 대조용
test_fp = {}
for kind in VARIANTS.values():
    clips = ev.load(kind, "test", HEAD)
    z = np.load(BASE / "cache" / (f"scores_{kind}_test.npz" if (BASE / "cache" / f"scores_{kind}_test.npz").exists() else f"scores_{kind}_dev_test.npz"))
    paths = [str(x) for x in z["paths"] if ev.meta[str(x)]["split"] == "test"]
    test_fp[kind] = {pathlib.Path(pth).name for pth, c in zip(paths, clips) if c["target"] == 0 and ev.judge(c, THR, K)[0]}

out = dict(head="head_v2_fp32" if H2 else "head_fp32", rule=dict(thr=THR, K=K, pool=POOL, refractory_s=REFR_S), stream=info, results={})
rows = []
for v, kind in VARIANTS.items():
    dp, dfile = dev_probs(v)
    res = dict(device_file=dfile, test_normal_fp_pc=len(test_fp[kind]))
    for st, wav in STREAMS.items():
        pp = pc_probs(kind, wav)
        res[f"pc_{st}"] = summarize(pp, st)
        if dp is not None:
            d = dp[wav]
            assert len(d) == len(pp), (len(d), len(pp))
            res[f"device_{st}"] = summarize(d, st)
            diff = np.abs(d - pp)
            res[f"device_vs_pc_{st}"] = dict(max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()),
                                             window_decision_agree_pct=float(((d >= THR) == (pp >= THR)).mean() * 100))
        for src in ("device", "pc"):
            if f"{src}_{st}" not in res:
                continue
            for e in res[f"{src}_{st}"]["events"]:
                e = dict(e)
                if "test_clip" in e:
                    e["test_clip_fp_pc"] = int(e["test_clip"] in test_fp[kind])
                rows.append(dict(variant=v, source=src, stream=st, **e))
        for src in ("device", "pc"):
            r = res.get(f"{src}_{st}")
            if r:
                extra = f" · 경보 난 음성 {r['voices_alarmed']}/250 (단계 {r['voices_alarmed_by_stage']})" if st == "mix" else ""
                print(f"[{v} {src:6s} {st:5s}] 경보 {r['alarms']}회 → FA/h {r['fa_per_h']:.1f} "
                      f"(음성 {r['in_voice']} · 소음 {r['in_noise']}, 불응 0 s {r['alarms_refr']['0s']} · 10 s {r['alarms_refr']['10s']}){extra}"
                      f" · 단계별 FA/h " + " / ".join(f"{x['fa_per_h']:.0f}" for x in r["by_stage"].values()))
        if f"device_vs_pc_{st}" in res:
            c = res[f"device_vs_pc_{st}"]
            print(f"[{v} 기기 vs PC {st}] 확률 차 최대 {c['max_abs_diff']:.4f} · 평균 {c['mean_abs_diff']:.5f} · 창 판정 일치 {c['window_decision_agree_pct']:.2f} %")
    out["results"][v] = res

sfx = "_h2" if H2 else ""
(BASE / "results" / f"fah{sfx}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
keys = ["variant", "source", "stream", "window", "t_s", "prob", "part", "voice", "stage", "snr_db", "test_clip", "test_clip_fp_pc", "bed_file", "offset_s"]
with open(BASE / "results" / f"fah_events{sfx}.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
