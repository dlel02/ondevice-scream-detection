"""수업용 head 전이학습 (입력 = FP32 YAMNet 521 점수의 슬라이딩 평균, 출력 = 비명 확률).
학습셋만 사용(개발 · 시험 미사용). 창 라벨 : 비명 구간과 50 % 이상 겹치면 1, 겹치지 않으면 0, 경계는 제외."""
import csv, io, sys, pathlib
import numpy as np
import tensorflow as tf

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
SR, W, HOP, NC = 16000, 15600, 7800, 521
POOLS, POS_OVERLAP, SEED = (1, 2, 4, 6), 0.5, 20261102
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


X, Y, G = [], [], []
for k, p in enumerate(z["paths"]):
    r = meta[str(p)]
    v, l = pooled_with_labels(SC[offs[k]:offs[k + 1]], (float(r["event_start"]), float(r["event_end"])), r["target"] == "1")
    keep = l >= 0
    X.append(v[keep]); Y.append(l[keep]); G.append(np.full(keep.sum(), k, np.int32))

# 무음 · 저레벨 잡음 네거티브 (무음에서 경보가 나지 않도록 bias 교정)
it = tf.lite.Interpreter(model_content=(BASE / "models" / "yamnet_fp32.tflite").read_bytes(), num_threads=4)
it.allocate_tensors()
I, O = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
extra = [np.zeros(SR * 6, np.float32)]
for db in (-80, -70, -60, -50, -45, -40, -35):
    for _ in range(6):
        n = rng.standard_normal(SR * 6).astype(np.float32)
        extra.append(n * (10 ** (db / 20)) / np.sqrt(np.mean(n ** 2)))
for k, y in enumerate(extra):
    seq = []
    for s in range(0, len(y) - W + 1, HOP):
        it.set_tensor(I, y[s:s + W]); it.invoke(); seq.append(it.get_tensor(O)[0].copy())
    v, l = pooled_with_labels(np.asarray(seq), (0, 0), False)
    X.append(v); Y.append(l); G.append(np.full(len(l), len(z["paths"]) + k, np.int32))

X, Y, G = np.concatenate(X), np.concatenate(Y).astype(np.float32), np.concatenate(G)
print(f"학습 샘플 {len(X):,} (비명 창 {int(Y.sum()):,} / 비명 아님 {int((1 - Y).sum()):,})")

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

(BASE / "models").mkdir(exist_ok=True)
np.savez(BASE / "models" / "head_fp32_weights.npz", *model.get_weights())
tfl = tf.lite.TFLiteConverter.from_keras_model(model).convert()
(BASE / "models" / "head_fp32.tflite").write_bytes(tfl)
print(f"head 파라미터 {model.count_params():,} · head_fp32.tflite {len(tfl) / 1024:.0f} KB · "
      f"에폭 {len(hist.history['loss'])} · 최고 val_auc {max(hist.history['val_auc']):.4f} · "
      f"0 벡터 입력 출력 {float(model.predict(np.zeros((1, NC), np.float32), verbose=0)[0][0]):.4f}")
