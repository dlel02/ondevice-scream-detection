"""head 재학습 v2 : 05_train_head.py와 같은 구조 · 시드 · 하이퍼파라미터에 '처음 듣는 소음' 정상 예시를 추가한다.
- 추가 정상 예시 : 136-2 공장 기타소리 중 말소리 없는 소음(NS) 가운데 'head 학습용' 세션 파일만 사용
  (세션 분할은 17_fah_stream.py → data/정상스트림/noise_split.csv. FA/h 스트림 세션과 겹치지 않음)
- 10 s 조각으로 자른 뒤 시드로 섞어 합계 1시간(NOISE_BUDGET_S)을 고르고, 조각마다 크기를 RMS −50 ~ −20 dBFS 중 무작위로 맞춘다
  (FA/h 스트림 구간 크기 −49 ~ −31 dBFS와 원래 녹음 크기 −20 dBFS를 덮는 범위). 16비트로 양자화한 뒤 YAMNet(FP32) 점수를 낸다.
- 라벨은 모두 0(비명 아님). 검증 분할(조기 종료용)은 파일 단위 그룹.
- 기존 학습셋(학습 1,000개) · 무음/저레벨 잡음 네거티브 · 개발 · 시험셋은 05와 같다. 개발셋 · 시험셋에는 소음을 넣지 않는다.
결과 : models/head_v2_fp32_weights.npz · models/head_v2_fp32.tflite · results/head_v2_train.json
사용: python 20_head_v2.py   (requirements.txt 환경)"""
import csv, io, json, math, random, sys, pathlib, warnings
import numpy as np
import tensorflow as tf
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore", category=wavfile.WavFileWarning)
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
SR, W, HOP, NC = 16000, 15600, 7800, 521
POOLS, POS_OVERLAP, SEED = (1, 2, 4, 6), 0.5, 20261102
CHUNK_S, NOISE_BUDGET_S, LEVEL_DBFS = 10.0, 3600.0, (-50.0, -20.0)
rng = np.random.default_rng(SEED)
tf.keras.utils.set_random_seed(SEED)

meta = {r["path"]: r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig"))}
z = np.load(BASE / "cache" / "scores_fp32_train.npz")
offs = np.concatenate([[0], np.cumsum(z["lens"])])
SC = z["scores"]


def pooled_with_labels(seq, ev, is_scream):
    n = len(seq)
    cs = np.vstack([np.zeros((1, NC), np.float32), np.cumsum(seq, axis=0)])
    vecs, labs = [], []
    for pool in POOLS:
        for i in range(n):
            lo = max(0, i - pool + 1)
            vecs.append((cs[i + 1] - cs[lo]) / (i + 1 - lo))
            if not is_scream:
                labs.append(0); continue
            t0, t1 = lo * HOP / SR, (i * HOP + W) / SR
            ov = max(0.0, min(t1, ev[1]) - max(t0, ev[0]))
            labs.append(1 if ov / (t1 - t0) >= POS_OVERLAP else (0 if ov <= 0 else -1))
    return np.asarray(vecs, np.float32), np.asarray(labs, np.int8)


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


it = tf.lite.Interpreter(model_content=(BASE / "models" / "yamnet_fp32.tflite").read_bytes(), num_threads=4)
it.allocate_tensors()
I, O = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]


def scores(y):
    out = []
    for s in range(0, len(y) - W + 1, HOP):
        it.set_tensor(I, y[s:s + W]); it.invoke(); out.append(it.get_tensor(O)[0].copy())
    return np.asarray(out, np.float32)


# ---- 기존 학습셋 (05와 같음) ----
X, Y, G = [], [], []
for k, p in enumerate(z["paths"]):
    r = meta[str(p)]
    v, l = pooled_with_labels(SC[offs[k]:offs[k + 1]], (float(r["event_start"]), float(r["event_end"])), r["target"] == "1")
    keep = l >= 0
    X.append(v[keep]); Y.append(l[keep]); G.append(np.full(keep.sum(), k, np.int32))
gid = len(z["paths"])

# ---- 무음 · 저레벨 잡음 네거티브 (05와 같음) ----
extra = [np.zeros(SR * 6, np.float32)]
for db in (-80, -70, -60, -50, -45, -40, -35):
    for _ in range(6):
        n = rng.standard_normal(SR * 6).astype(np.float32)
        extra.append(n * (10 ** (db / 20)) / np.sqrt(np.mean(n ** 2)))
for k, y in enumerate(extra):
    v, l = pooled_with_labels(scores(y), (0, 0), False)
    X.append(v); Y.append(l); G.append(np.full(len(l), gid + k, np.int32))
gid += len(extra)
n_base = sum(len(x) for x in X)

# ---- 추가 : 처음 듣는 소음(head 학습용 세션) 1시간 ----
split = [r for r in csv.DictReader(open(BASE / "data" / "정상스트림" / "noise_split.csv", encoding="utf-8-sig")) if r["role"] == "train"]
chunks = []                                          # (파일 번호, 시작 샘플, 길이)
for fi, r in enumerate(split):
    n = int(float(r["sec"]) * SR); c = int(CHUNK_S * SR)
    for s in range(0, max(1, n - c + 1), c):
        if min(c, n - s) >= W:
            chunks.append((fi, s, min(c, n - s)))
order = list(range(len(chunks))); random.Random(SEED).shuffle(order)
pick, tot = [], 0
for j in order:
    if tot >= NOISE_BUDGET_S * SR:
        break
    pick.append(chunks[j]); tot += chunks[j][2]
pick.sort()
lvl_rng = np.random.default_rng(SEED + 1)
cache, nz_sessions, nz_vecs = {}, {}, 0
for fi, s, n in pick:
    if fi not in cache:
        cache.clear(); cache[fi] = read_mono(NOISE_DIR / split[fi]["file"])
    y = cache[fi][s:s + n].astype(np.float64)
    y *= 10 ** (lvl_rng.uniform(*LEVEL_DBFS) / 20) / max(np.sqrt(np.mean(y ** 2)), 1e-9)
    y = (np.round(np.clip(y, -1, 1) * 32767) / 32768).astype(np.float32)
    v, l = pooled_with_labels(scores(y), (0, 0), False)
    X.append(v); Y.append(l); G.append(np.full(len(l), gid + fi, np.int32))
    nz_sessions[split[fi]["session"]] = nz_sessions.get(split[fi]["session"], 0) + n / SR
    nz_vecs += len(l)
print(f"추가 소음 : 조각 {len(pick)}개 · {tot / SR / 60:.1f}분 · 파일 {len({p[0] for p in pick})}개 · 세션별 분 "
      + ", ".join(f"{k} {v / 60:.1f}" for k, v in sorted(nz_sessions.items())) + f" · 학습 벡터 {nz_vecs:,} (기존 {n_base:,})")

X, Y, G = np.concatenate(X), np.concatenate(Y).astype(np.float32), np.concatenate(G)
print(f"학습 샘플 {len(X):,} (비명 창 {int(Y.sum()):,} / 비명 아님 {int((1 - Y).sum()):,})")

# ---- 학습 (05와 같음) ----
groups = np.unique(G); rng.shuffle(groups)
val_g = set(groups[: max(1, int(len(groups) * 0.1))].tolist())
vm = np.array([g in val_g for g in G])
Xtr, Ytr, Xva, Yva = X[~vm], Y[~vm], X[vm], Y[vm]
cw = {0: float(len(Ytr) / (2 * (1 - Ytr).sum())), 1: float(len(Ytr) / (2 * Ytr.sum()))}

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(NC,)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(name="auc"), "accuracy"])
hist = model.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=40, batch_size=512, class_weight=cw, verbose=2,
                 callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=6, restore_best_weights=True),
                            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=3, min_lr=1e-5)])

np.savez(BASE / "models" / "head_v2_fp32_weights.npz", *model.get_weights())
tfl = tf.lite.TFLiteConverter.from_keras_model(model).convert()
(BASE / "models" / "head_v2_fp32.tflite").write_bytes(tfl)
info = dict(noise_chunks=len(pick), noise_min=tot / SR / 60, noise_files=len({p[0] for p in pick}), noise_sessions_min={k: v / 60 for k, v in nz_sessions.items()},
            noise_level_dbfs=LEVEL_DBFS, chunk_s=CHUNK_S, noise_vectors=nz_vecs, base_vectors=n_base, samples=len(X), pos=int(Y.sum()),
            epochs=len(hist.history["loss"]), best_val_auc=float(max(hist.history["val_auc"])), params=int(model.count_params()), tflite_kb=len(tfl) / 1024)
(BASE / "results" / "head_v2_train.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"head v2 파라미터 {model.count_params():,} · head_v2_fp32.tflite {len(tfl) / 1024:.0f} KB · 에폭 {info['epochs']} · 최고 val_auc {info['best_val_auc']:.4f}")
