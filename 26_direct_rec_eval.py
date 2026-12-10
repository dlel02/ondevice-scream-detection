"""직접 녹음 비명(짧은 비명) 합성 평가.
- 합성 : 시험셋(시험_비명_500)과 같은 방식 — 배경소음 고정 + 비명 크기만 조정해 목표 SNR, 앞뒤 5 s 배경소음, 16 kHz,
         SNR은 녹음 전체 RMS 기준, 넘침 시 0.99로 정규화. 단계별 SNR 1단계 20~30 · 2단계 10~20 · 3단계 −5~10 dB.
         녹음 13개 × 배경 9환경(단계마다 3환경) = 117개. 배경 클립 · 구간 · SNR은 시드 고정 무작위.
- 판정 : 시험셋과 같음 — 창 점수 2창 평균 → head v1 → 0.85 이상 연속 3창이면 경보, 경보 창이 비명 구간(5 s ~ 5 s + 녹음 길이)과
         겹치면 감지. 실험군 B · C1 · C2 · C3M3 · C4. 연속 창 수(K) 1 · 2도 참고로 함께 계산.
산출 : data/직접녹음_비명_합성/(wav + labels.csv), results/direct_rec.json
사용 : python 26_direct_rec_eval.py   (requirements.txt 환경)"""
import csv, io, json, math, random, shutil, sys, pathlib
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import tensorflow as tf

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
ROOT = DATA_ROOT
REC = BASE / "data" / "직접녹음_비명"
OUT = BASE / "data" / "직접녹음_비명_합성"
BG = ROOT / "배경소음_250"
SR, W, HOP, POOL, THR, K = 16000, 15600, 7800, 2, 0.85, 3
PAD = 5.0
SEED = 20261208
SNR_RANGES = {1: (20.0, 30.0), 2: (10.0, 20.0), 3: (-5.0, 10.0)}
FR = 320


def rms(a):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64))))) if a.size else 0.0


def read_mono(p):
    sr, d = wavfile.read(p)
    if d.ndim > 1:
        d = d.mean(axis=1)
    a = d.astype(np.float32) / float(np.iinfo(d.dtype).max) if np.issubdtype(d.dtype, np.integer) else d.astype(np.float32)
    if sr != SR:
        g = math.gcd(sr, SR); a = resample_poly(a, SR // g, sr // g).astype(np.float32)
    return a


# ---------------------------------------------------------------- 1. 합성
rng = random.Random(SEED)
recs = [r for r in csv.DictReader(open(REC / "labels.csv", encoding="utf-8-sig")) if r["on_device"] == "1"]
bg_rows = list(csv.DictReader(open(BG / "background_manifest.csv", encoding="utf-8-sig")))
envs = sorted({(int(r["stage"]), r["environment"]) for r in bg_rows})
assert len(envs) == 9, envs
if OUT.exists():
    shutil.rmtree(OUT)
labels, idx, normalized = [], 0, 0
for r in recs:
    y = read_mono(REC / r["file"])
    m = len(y) // FR; fdb = 20 * np.log10(np.sqrt((y[:m * FR].reshape(m, FR) ** 2).mean(1)) + 1e-12)
    act = np.where(fdb > max(np.percentile(fdb, 10) + 15, fdb.max() - 30))[0]
    a0, a1 = act[0] * FR / SR, (act[-1] + 1) * FR / SR                  # 실제 소리 구간(참고 기록)
    for stage, env in envs:
        idx += 1
        bg = rng.choice([b for b in bg_rows if int(b["stage"]) == stage and b["environment"] == env])
        noise = read_mono(BG / bg["clip_file"])
        pad = int(PAD * SR); n = len(y) + 2 * pad
        s0 = rng.randint(0, len(noise) - n); bed = noise[s0:s0 + n].copy()
        active_noise = bed[pad:pad + len(y)]
        lo, hi = SNR_RANGES[stage]; snr = rng.uniform(lo, hi)
        gain = rms(active_noise) * 10 ** (snr / 20) / rms(y)
        mix = bed.copy(); mix[pad:pad + len(y)] += y * gain
        pk = float(np.abs(mix).max()); og = 1.0
        if pk > 0.99:
            og = 0.99 / pk; mix *= og; normalized += 1
        name = f"direct_s{stage}_{idx:03d}_{r['speaker']}_snr_{snr:+06.2f}dB.wav"
        d = OUT / f"{stage}단계" / env; d.mkdir(parents=True, exist_ok=True)
        wavfile.write(d / name, SR, (np.clip(mix, -1, 1) * 32767).astype(np.int16))
        labels.append(dict(audio_file=name, audio_path=str((d / name).relative_to(BASE)), stage=stage, environment=env, target=1,
                           gender=r["gender"], speaker=r["speaker"], source=r["file"], event_start_sec=PAD,
                           event_end_sec=round(PAD + len(y) / SR, 4), active_start_sec=round(PAD + a0, 3), active_end_sec=round(PAD + a1, 3),
                           active_dur_sec=round(a1 - a0, 3), target_snr_db=round(snr, 3),
                           achieved_snr_db=round(20 * math.log10(rms(y * gain) / rms(active_noise)), 3), peak_normalized=int(og < 1),
                           noise_clip=bg["clip_file"]))
with open(OUT / "labels.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(labels[0])); w.writeheader(); w.writerows(labels)
print(f"합성 {len(labels)}개 (녹음 {len(recs)} × 환경 9, 정규화 {normalized}) → {OUT}")

# ---------------------------------------------------------------- 2. 실험군 점수
def interp(p):
    it = tf.lite.Interpreter(model_content=pathlib.Path(p).read_bytes(), num_threads=4); it.allocate_tensors()
    return it, it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]


def run(mdl, x):
    it, i, o = mdl; it.set_tensor(i, np.ascontiguousarray(x)); it.invoke(); return it.get_tensor(o).copy()


def sigmoid(v):
    return 1 / (1 + np.exp(-np.clip(v, -60, 60)))


M = BASE / "models"
FE = interp(M / "c3_frontend_fp32.tflite")
GROUPS = {"B": ("wave", interp(M / "yamnet_fp32.tflite")), "C1": ("wave", interp(M / "yamnet_fp16.tflite")),
          "C2": ("wave", interp(M / "yamnet_dint8.tflite")), "C3M3": ("logit", interp(M / "c3_backbone_logit_m3.tflite")),
          "C4": ("logit", interp(M / "c4_backbone_logit_qat.tflite"))}
hw = np.load(M / "head_fp32_weights.npz"); Wt = [hw[f"arr_{i}"] for i in range(6)]


def head(x):
    h = np.maximum(x @ Wt[0] + Wt[1], 0); h = np.maximum(h @ Wt[2] + Wt[3], 0)
    return sigmoid(h @ Wt[4] + Wt[5])[:, 0]


def probs(y, g):
    typ, mdl = GROUPS[g]
    if len(y) < W:
        y = np.pad(y, (0, W - len(y)))
    sc = []
    for s in range(0, len(y) - W + 1, HOP):
        win = y[s:s + W]
        sc.append(run(mdl, win)[0] if typ == "wave" else sigmoid(run(mdl, run(FE, win)[0][None])[0]))
    sc = np.asarray(sc, np.float32); p = sc.copy(); p[1:] = (sc[1:] + sc[:-1]) / 2        # 2창 평균
    return head(p)


def judge(p, ev, k):
    run_, alarms = 0, []
    for i, v in enumerate(p >= THR):
        run_ = run_ + 1 if v else 0
        if run_ >= k:
            alarms.append(i)
    inside = [i for i in alarms if i * HOP / SR < ev[1] and (i * HOP + W) / SR > ev[0]]
    return bool(inside), len(alarms) > len(inside), (inside[0] * HOP + W) / SR - ev[0] if inside else None


clips = []
for lb in labels:
    sr, d = wavfile.read(BASE / lb["audio_path"]); y = d.astype(np.float32) / 32768.0
    ev = (lb["event_start_sec"], lb["event_end_sec"])
    c = dict(lb)
    for g in GROUPS:
        p = probs(y, g)
        inwin = [i for i in range(len(p)) if i * HOP / SR < ev[1] and (i * HOP + W) / SR > ev[0]]
        c[f"{g}_max_in"] = round(float(p[inwin].max()), 4)
        for k in (1, 2, 3):
            det, outside, t = judge(p, ev, k)
            c[f"{g}_K{k}"] = int(det); c[f"{g}_K{k}_out"] = int(outside)
    clips.append(c)


def rate(rows, key):
    return round(100 * sum(r[key] for r in rows) / len(rows), 1) if rows else None


summary = {}
for g in GROUPS:
    s = {}
    for k in (1, 2, 3):
        s[f"K{k}"] = dict(recall=rate(clips, f"{g}_K{k}"), detected=sum(c[f"{g}_K{k}"] for c in clips), n=len(clips),
                          **{f"stage{st}": rate([c for c in clips if c["stage"] == st], f"{g}_K{k}") for st in (1, 2, 3)},
                          outside_any=sum(c[f"{g}_K{k}_out"] for c in clips),
                          outside_only=sum(c[f"{g}_K{k}_out"] and not c[f"{g}_K{k}"] for c in clips))
    s["speaker_K3"] = {sp: rate([c for c in clips if c["speaker"] == sp], f"{g}_K3") for sp in sorted({c["speaker"] for c in clips})}
    s["mean_max_prob_in_event"] = round(float(np.mean([c[f"{g}_max_in"] for c in clips])), 3)
    s["share_max_ge_thr"] = rate([dict(v=c[f"{g}_max_in"] >= THR) for c in clips], "v")
    summary[g] = s

# 참고 : 같은 규칙의 시험셋(비명 500 · 2.0~27.7 s) 재현율, 개발셋 정상 250개 오경보(K별, B)
acc = json.load(open(BASE / "results" / "accuracy.json", encoding="utf-8"))
c4q = json.load(open(BASE / "results" / "c4_qat.json", encoding="utf-8"))["results"]
ref_kind = {"B": "fp32", "C1": "fp16", "C2": "dint8", "C3M3": "c3m3"}
ref = {}
for g in GROUPS:
    t = acc["results"][ref_kind[g]]["test"] if g in ref_kind else c4q["c4"]["test"]
    ref[g] = dict(recall=round(t["recall"], 1), stage1=round(t["recall_1"], 1), stage2=round(t["recall_2"], 1), stage3=round(t["recall_3"], 1))
dev_fp_B = {f"K{x['K']}": x["fp"] for x in acc["grid"] if x["thr"] == THR}
per_rec = {}
for c in clips:
    e = per_rec.setdefault(c["source"], dict(speaker=c["speaker"], active_dur_sec=c["active_dur_sec"], B_K3=0, C4_K3=0, n=0))
    e["B_K3"] += c["B_K3"]; e["C4_K3"] += c["C4_K3"]; e["n"] += 1

json.dump(dict(rule=dict(pool=POOL, thr=THR, K=K), synthesis=dict(seed=SEED, n=len(labels), n_recordings=len(recs), snr_ranges=SNR_RANGES,
                                                                pad_sec=PAD, normalized=normalized),
               summary=summary, test_set_reference=ref, dev_normal_fp_B_by_K=dev_fp_B, per_recording=per_rec, clips=clips),
          open(BASE / "results" / "direct_rec.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

print(f"\n규칙 : {POOL}창 평균 · {THR} · 연속 {K}창 | 직접 녹음 합성 {len(clips)}개 (단계마다 {len(clips) // 3})")
for g in GROUPS:
    s, r_ = summary[g], ref[g]
    print(f"[{g:4s}] K3 재현율 {s['K3']['recall']:5.1f} (단계 {s['K3']['stage1']}/{s['K3']['stage2']}/{s['K3']['stage3']}, 구간 밖 경보만 {s['K3']['outside_only']}) "
          f"| K2 {s['K2']['recall']:5.1f} | K1 {s['K1']['recall']:5.1f} | 구간 안 최대확률 평균 {s['mean_max_prob_in_event']} "
          f"| 시험셋 {r_['recall']} ({r_['stage1']}/{r_['stage2']}/{r_['stage3']})")
print("B 화자별 K3 :", summary["B"]["speaker_K3"], "| C4 화자별 K3 :", summary["C4"]["speaker_K3"])
print("개발셋 정상 250개 오경보(B, 임계 0.85) :", dev_fp_B)
for f, e in per_rec.items():
    print(f"  {f:22s} {e['speaker']} 소리 {e['active_dur_sec']:.2f}s  B {e['B_K3']}/{e['n']}  C4 {e['C4_K3']}/{e['n']}")
