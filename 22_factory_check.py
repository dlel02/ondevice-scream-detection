"""head v2 보조 확인(PC) → results/factory_check.json
① 공장 소음 위 비명 재현율 : 시험 비명 원음 500개(시험셋과 같은 단계 · SNR)를 FA/h 스트림용 세션 소음 위에 시험셋과 같은 방식으로 합성
   (소음 원래 크기 고정 + 음성 gain, 앞뒤 5 s, 클립 최댓값 0.99 넘으면 클립 전체 축소). 소음을 '정상'으로 배운 head가 공장 안 비명까지
   놓치지 않는지 본다. B(FP32 점수) · C2(동적 INT8 점수) × head v1 · v2, 판정 규칙은 각 head의 개발셋 선정값.
② head 학습용 세션 중 학습에 안 쓴 소음 조각 : 20_head_v2.py가 고르지 않은 10 s 조각(같은 세션 · 다른 구간)에서 시간당 경보.
   같은 세션에서는 줄고 스트림(다른 세션)에서는 덜 줄면 '세션 간 일반화 부족'으로 본다.
사용: python 22_factory_check.py   (requirements.txt 환경)"""
import csv, importlib.util, json, math, random, pathlib, warnings
import numpy as np
import tensorflow as tf
from scipy.io import wavfile
from scipy.signal import resample_poly

# 표준 출력 UTF-8 설정은 06_evaluate.py를 불러올 때 적용된다
warnings.filterwarnings("ignore", category=wavfile.WavFileWarning)
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
spec = importlib.util.spec_from_file_location("ev", BASE / "06_evaluate.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
SR, W, HOP, POOL, PAD = ev.SR, ev.W, ev.HOP, ev.POOL, 5.0
SEED, CHUNK_S, NOISE_BUDGET_S, LEVEL_DBFS = 20261102, 10.0, 3600.0, (-50.0, -20.0)   # 20_head_v2.py와 같은 값


def head_fn(path):
    hw = np.load(path); Wt = [hw[f"arr_{i}"] for i in range(6)]

    def f(x):
        h = np.maximum(x @ Wt[0] + Wt[1], 0)
        h = np.maximum(h @ Wt[2] + Wt[3], 0)
        return 1 / (1 + np.exp(-(h @ Wt[4] + Wt[5])))[:, 0]
    return f


HEADS = {"v1": (head_fn(BASE / "models" / "head_fp32_weights.npz"), json.load(open(BASE / "results" / "accuracy.json", encoding="utf-8"))["rule"]),
         "v2": (head_fn(BASE / "models" / "head_v2_fp32_weights.npz"), json.load(open(BASE / "results" / "accuracy_v2.json", encoding="utf-8"))["rule"])}
KINDS = {"B": "fp32", "C2": "dint8"}


def read_mono(p):
    sr, d = wavfile.read(audio(p))
    if d.ndim > 1:
        d = d.mean(axis=1)
    a = d.astype(np.float32) / float(np.iinfo(d.dtype).max) if np.issubdtype(d.dtype, np.integer) else d.astype(np.float32)
    a = np.nan_to_num(a, copy=False)
    if sr != SR:
        g = math.gcd(sr, SR)
        a = resample_poly(a, SR // g, sr // g).astype(np.float32)
    return a


def rms(a):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64))))) if a.size else 0.0


ITS = {}
for kind in KINDS.values():
    it = tf.lite.Interpreter(model_content=(BASE / "models" / f"yamnet_{kind}.tflite").read_bytes(), num_threads=4)
    it.allocate_tensors(); ITS[kind] = (it, it.get_input_details()[0]["index"], it.get_output_details()[0]["index"])


def scores(kind, y):
    it, I, O = ITS[kind]; out = []
    for s in range(0, len(y) - W + 1, HOP):
        it.set_tensor(I, y[s:s + W]); it.invoke(); out.append(it.get_tensor(O)[0].copy())
    return np.asarray(out, np.float32)


def probs(seq, hf):
    cs = np.vstack([np.zeros((1, seq.shape[1]), np.float32), np.cumsum(seq, axis=0)])
    idx = np.arange(len(seq)); lo = np.maximum(0, idx - POOL + 1)
    return hf((cs[idx + 1] - cs[lo]) / (idx + 1 - lo)[:, None])


def alarms(p, thr, K, refr=5.0):
    run, last, n = 0, -1e9, 0
    for i, a in enumerate(p >= thr):
        run = run + 1 if a else 0
        if run == K:
            t = (i * HOP + W) / SR
            if t - last > refr:
                n += 1; last = t
    return n


split = list(csv.DictReader(open(BASE / "data" / "정상스트림" / "noise_split.csv", encoding="utf-8-sig")))
out = {}

# ① 공장 소음 위 비명
cache = BASE / "cache" / "factory_scream_scores.npz"
labels = list(csv.DictReader(open(DATA_ROOT / "시험_비명_500" / "recall_labels.csv", encoding="utf-8-sig")))
if cache.exists():
    z = np.load(cache, allow_pickle=True); seqs = {k: list(z[k]) for k in KINDS.values()}; evs = list(z["evs"])
else:
    rng = random.Random(SEED)
    stream_files = [r["file"] for r in split if r["role"] == "stream"]
    noise_cache = {}
    seqs, evs = {k: [] for k in KINDS.values()}, []
    for j, r in enumerate(labels):
        voice = read_mono(r["scream_source"])
        f = rng.choice(stream_files)
        if f not in noise_cache:
            if len(noise_cache) > 8:
                noise_cache.clear()
            noise_cache[f] = read_mono(NOISE_DIR / f)
        noise = noise_cache[f]
        pad = int(PAD * SR); n = voice.size + 2 * pad
        if noise.size >= n:
            s = rng.randint(0, noise.size - n); bed = noise[s:s + n].copy()
        else:
            bed = np.tile(noise, math.ceil(n / noise.size))[:n].copy()
        act = bed[pad:pad + voice.size]
        mixed = bed.copy(); mixed[pad:pad + voice.size] += voice * (rms(act) * 10 ** (float(r["snr_db"]) / 20) / rms(voice))
        peak = float(np.max(np.abs(mixed)))
        if peak > 0.99:
            mixed *= 0.99 / peak
        y = (np.round(np.clip(mixed, -1, 1) * 32767) / 32768).astype(np.float32)
        for kind in KINDS.values():
            seqs[kind].append(scores(kind, y))
        evs.append((PAD, PAD + voice.size / SR))
        if (j + 1) % 100 == 0:
            print(f"  공장 소음 위 비명 {j + 1}/{len(labels)}")
    np.savez(cache, evs=np.array(evs), **{k: np.array(v, dtype=object) for k, v in seqs.items()})
res = {}
for v, kind in KINDS.items():
    for hn, (hf, rule) in HEADS.items():
        det = [ev.judge(dict(prob=probs(seq, hf), ev=tuple(e)), rule["thr"], rule["K"]) for seq, e in zip(seqs[kind], evs)]
        hit = np.array([d[1] for d in det]); st = np.array([r["stage"] for r in labels])
        res[f"{v}_{hn}"] = dict(recall=float(hit.mean() * 100), **{f"recall_{s}": float(hit[st == s].mean() * 100) for s in ("1", "2", "3")},
                               outside_only=int(sum(d[0] and not d[1] for d in det)))
        m = res[f"{v}_{hn}"]
        print(f"[공장 비명 {v} head {hn}] 재현율 {m['recall']:.1f} · 단계 {m['recall_1']:.1f}/{m['recall_2']:.1f}/{m['recall_3']:.1f} · 구간 밖만 {m['outside_only']}")
out["factory_scream"] = dict(n=len(labels), note="시험 비명 원음 500 + 스트림용 세션 소음(원래 크기), 시험셋 합성 방식", results=res)

# ② head 학습용 세션 중 학습에 안 쓴 소음 조각
train = [r for r in split if r["role"] == "train"]
chunks = []
for fi, r in enumerate(train):
    n = int(float(r["sec"]) * SR); c = int(CHUNK_S * SR)
    for s in range(0, max(1, n - c + 1), c):
        if min(c, n - s) >= W:
            chunks.append((fi, s, min(c, n - s)))
order = list(range(len(chunks))); random.Random(SEED).shuffle(order)
used, tot = set(), 0
for j in order:
    if tot >= NOISE_BUDGET_S * SR:
        break
    used.add(j); tot += chunks[j][2]
rest = [chunks[j] for j in range(len(chunks)) if j not in used]
used_files = {chunks[j][0] for j in used}
lvl = np.random.default_rng(SEED + 7)
GROUPS = {"same_file": "같은 파일의 다른 구간", "unused_file": "학습에 안 쓴 파일(같은 세션)"}
acc_ = {g: dict(cnt={hn: 0 for hn in HEADS}, above={hn: 0 for hn in HEADS}, nwin=0, secs=0.0, chunks=0, files=set()) for g in GROUPS}
cur = (None, None)
for fi, s, n in rest:
    g = acc_["same_file" if fi in used_files else "unused_file"]
    if cur[0] != fi:
        cur = (fi, read_mono(NOISE_DIR / train[fi]["file"]))
    y = cur[1][s:s + n].astype(np.float64)
    y *= 10 ** (lvl.uniform(*LEVEL_DBFS) / 20) / max(np.sqrt(np.mean(y ** 2)), 1e-9)
    y = (np.round(np.clip(y, -1, 1) * 32767) / 32768).astype(np.float32)
    seq = scores("fp32", y); g["nwin"] += len(seq); g["secs"] += n / SR; g["chunks"] += 1; g["files"].add(fi)
    for hn, (hf, rule) in HEADS.items():
        p = probs(seq, hf); g["cnt"][hn] += alarms(p, rule["thr"], rule["K"]); g["above"][hn] += int((p >= rule["thr"]).sum())
out["train_session_heldout"] = {}
for gk, label in GROUPS.items():
    g = acc_[gk]
    out["train_session_heldout"][gk] = dict(label=label, chunks=g["chunks"], files=len(g["files"]), minutes=g["secs"] / 60, windows=g["nwin"],
                                            results={hn: dict(alarms=g["cnt"][hn], fa_per_h=g["cnt"][hn] / (g["secs"] / 3600),
                                                              window_above_pct=g["above"][hn] / g["nwin"] * 100) for hn in HEADS})
    for hn, m in out["train_session_heldout"][gk]["results"].items():
        print(f"[{label} {g['secs'] / 60:.0f}분 · 파일 {len(g['files'])}개 · B head {hn}] 경보 {m['alarms']}회 → {m['fa_per_h']:.1f}회/h · 임계값 넘는 창 {m['window_above_pct']:.1f} %")
(BASE / "results" / "factory_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
