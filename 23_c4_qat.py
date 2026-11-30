"""C4 양자화 인식 학습(QAT) — 최적화 전략 문서 2장 C4 설정
진행 조건 : C3 전체 INT8 사후 양자화(C3L)의 시험셋 재현율 하락 11.2 %p > 1 %p.
- 백본 : 공개 YAMNet Keras 구현 + 공개 가중치(10_c3_full_int8.py와 같음). 출력은 logit, 시그모이드는 FP32로 밖에서 계산(C3L과 같은 구성).
- 배치 정규화 통계 고정 : BN을 합성곱 가중치 · 편향에 미리 접어 넣음(TFLite 변환 때 접히는 것과 같은 계산).
  ReLU는 합성곱 층의 활성 함수로 둔다(tfmot은 합성곱 뒤 별도 ReLU 층이 있으면 그 합성곱의 가중치 양자화를 끔).
- 가짜 양자화 : TF Model Optimization 기본 8비트(합성곱 가중치 채널별 · 깊이별 합성곱 · Dense 가중치 텐서별 대칭, 활성값 텐서별 비대칭).
  활성값 범위 초깃값 = 학습 창 400개의 실제 최솟값 · 최댓값(기본 ±6에서 시작하면 짧은 학습 동안 범위가 덜 수렴함), 이후 이동 평균으로 갱신.
- 학습 데이터 : 학습셋 1,000 클립 + 무음 · 저레벨 잡음 네거티브(05_train_head.py와 같음). 전처리는 배포와 같은 c3_frontend_fp32.tflite.
  샘플 = 연속 창 쌍(i−1, i) → 각 창 logit → 시그모이드 → 2창 평균 → head v1(FP32, 고정) → 비명 확률.
  라벨 = 2창 구간이 비명 구간과 50 % 이상 겹치면 1, 안 겹치면 0, 경계 제외(05와 같은 규칙). 손실 BCE(클래스 균형 가중치).
- 학습 설정 : Adam 1e-5 · 최대 5 에폭 · 배치 64쌍(창 128개).
- 검증 : 학습 클립 10 %(05와 같은 시드 → 같은 클립)를 떼어 에폭마다 클립 단위 판정(0.85 · 연속 3창) F1 → 가장 좋은 에폭 사용, 2에폭 개선 없으면 중단.
- 변환 : 입력 [1, 96, 64] FP32 → 본체 INT8 → logit FP32 → models/c4_backbone_logit_qat.tflite (C3L과 같은 입출력, 앱에서 바로 교체 가능)
- 평가 : 개발 · 시험 전체 창 점수 → cache/scores_c4_dev_test.npz, head v1 · 판정 규칙 고정 → results/c4_qat.json
  head INT8(c4_hq)도 함께 기록(대표 데이터 = C4 개발셋 2창 평균 점수 400개, 10_c3_full_int8.py와 같은 방식).
사용: python 23_c4_qat.py   (requirements.txt 환경)"""
import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"          # tfmot은 Keras 2(tf_keras)에서 동작
import csv, importlib.util, json, shutil, sys, tempfile, time, pathlib
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
import tf_keras
from scipy.io import wavfile

from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
spec = importlib.util.spec_from_file_location("ev", BASE / "06_evaluate.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)      # 표준 출력 UTF-8 설정 포함
sys.path.insert(0, str(BASE / "third_party" / "yamnet"))
import params as yparams, yamnet as ylib                                     # 공개 YAMNet Keras 구현 (수정 없음)
from tf_keras import Model, layers


def log(*a):
    print(*a, flush=True)


SR, W, HOP, NC = 16000, 15600, 7800, 521
SEED = 20261102                                   # 05_train_head.py와 같은 시드 → 같은 검증 클립 · 같은 잡음 네거티브
LR, EPOCHS, BATCH, PATIENCE, CALIB, POS_OVERLAP = 1e-5, 5, 64, 2, 400, 0.5
rule = json.load(open(BASE / "results" / "accuracy.json", encoding="utf-8"))["rule"]
THR, K = rule["thr"], rule["K"]
tf.random.set_seed(SEED)
rng = np.random.default_rng(SEED)
P = yparams.Params()
T0 = time.time()

# ---------------------------------------------------------------- 1. Keras YAMNet · BN 접기
h5 = pathlib.Path(tempfile.gettempdir()) / "yamnet_course.h5"               # HDF5는 한글 경로를 못 다뤄 ASCII 경로로 복사
shutil.copy(BASE / "third_party" / "yamnet" / "yamnet.h5", h5)
full = ylib.yamnet_frames_model(P); full.load_weights(str(h5))
inp = layers.Input(shape=(P.patch_frames, P.patch_bands))
preds, _ = ylib.yamnet(inp, P)
orig = Model(inp, preds)
for a, b in zip([l for l in full.layers if l.weights], [l for l in orig.layers if l.weights]):
    b.set_weights(a.get_weights())
orig_logit = Model(inp, orig.layers[-2].output)


def fold(conv, bn, depthwise):
    k = conv.get_weights()[0]
    wd = {w.name.split("/")[-1].split(":")[0]: v for w, v in zip(bn.weights, bn.get_weights())}
    s = wd.get("gamma", 1.0) / np.sqrt(wd["moving_variance"] + bn.epsilon)
    k = k * (s[None, None, :, None] if depthwise else s[None, None, None, :])
    return [k.astype(np.float32), (wd["beta"] - wd["moving_mean"] * s).astype(np.float32)]


x_in = layers.Input(shape=(P.patch_frames, P.patch_bands), name="patch")
net = layers.Reshape((P.patch_frames, P.patch_bands, 1), name="reshape")(x_in)
folds = []
for i, (fun, kernel, stride, filters) in enumerate(ylib._YAMNET_LAYER_DEFS):
    n = f"layer{i + 1}"
    if fun is ylib._conv:
        c = layers.Conv2D(filters, kernel, strides=stride, padding=P.conv_padding, activation="relu", name=f"{n}_conv")
        net = c(net); folds.append((c, f"{n}/conv", f"{n}/conv/bn", False))
    else:
        d = layers.DepthwiseConv2D(kernel, strides=stride, padding=P.conv_padding, activation="relu", name=f"{n}_dw")
        net = d(net); folds.append((d, f"{n}/depthwise_conv", f"{n}/depthwise_conv/bn", True))
        c = layers.Conv2D(filters, (1, 1), padding=P.conv_padding, activation="relu", name=f"{n}_pw")
        net = c(net); folds.append((c, f"{n}/pointwise_conv", f"{n}/pointwise_conv/bn", False))
dense = layers.Dense(NC, name="logits")
folded = Model(x_in, dense(layers.GlobalAveragePooling2D(name="gap")(net)))
for lay, cn, bn, dw in folds:
    lay.set_weights(fold(orig.get_layer(cn), orig.get_layer(bn), dw))
dense.set_weights(orig.layers[-2].get_weights())

# ---------------------------------------------------------------- 2. 학습 데이터 (창 → log-mel 패치)
fe = tf.lite.Interpreter(model_content=(BASE / "models" / "c3_frontend_fp32.tflite").read_bytes(), num_threads=4)
fe.allocate_tensors(); FI, FO = fe.get_input_details()[0]["index"], fe.get_output_details()[0]["index"]


def to_patches(y):
    if len(y) < W:
        y = np.pad(y, (0, W - len(y)))
    out = []
    for s in range(0, len(y) - W + 1, HOP):
        fe.set_tensor(FI, np.ascontiguousarray(y[s:s + W])); fe.invoke(); out.append(fe.get_tensor(FO)[0].copy())
    return np.stack(out)


rows = [r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig")) if r["split"] == "train"]
pats, clips = [], []
for k, r in enumerate(rows):
    p = to_patches(wavfile.read(audio(r["path"]))[1].astype(np.float32) / 32768.0)
    clips.append(dict(start=sum(len(x) for x in pats), n=len(p), target=int(r["target"]),
                      ev=(float(r["event_start"]), float(r["event_end"])), real=True))
    pats.append(p)
extra = [np.zeros(SR * 6, np.float32)]                                       # 05와 같은 무음 · 저레벨 잡음 네거티브
for db in (-80, -70, -60, -50, -45, -40, -35):
    for _ in range(6):
        nz = rng.standard_normal(SR * 6).astype(np.float32)
        extra.append(nz * (10 ** (db / 20)) / np.sqrt(np.mean(nz ** 2)))
for y in extra:
    p = to_patches(y)
    clips.append(dict(start=sum(len(x) for x in pats), n=len(p), target=0, ev=(0.0, 0.0), real=False))
    pats.append(p)
PAT = np.concatenate(pats).astype(np.float32); del pats
groups = np.arange(len(clips)); rng.shuffle(groups)
val_g = set(groups[: max(1, int(len(groups) * 0.1))].tolist())


def label2(c, i):
    if c["target"] == 0:
        return 0
    lo = max(0, i - 1)
    t0, t1 = lo * HOP / SR, (i * HOP + W) / SR
    ov = max(0.0, min(t1, c["ev"][1]) - max(t0, c["ev"][0]))
    return 1 if ov / (t1 - t0) >= POS_OVERLAP else (0 if ov <= 0 else -1)


def pairs(cids):
    a, b, y = [], [], []
    for ci in cids:
        c = clips[ci]
        for i in range(c["n"]):
            lab = label2(c, i)
            if lab >= 0:
                a.append(c["start"] + max(0, i - 1)); b.append(c["start"] + i); y.append(lab)
    return np.array(a), np.array(b), np.array(y, np.float32)


tr_ids = [i for i in range(len(clips)) if i not in val_g]
va_ids = [i for i in range(len(clips)) if i in val_g]
ta, tb, ty = pairs(tr_ids)
va, vb, vy = pairs(va_ids)
cw = {0: len(ty) / (2 * (1 - ty).sum()), 1: len(ty) / (2 * ty.sum())}
tw = np.where(ty == 1, cw[1], cw[0]).astype(np.float32)
vw = np.where(vy == 1, cw[1], cw[0]).astype(np.float32)
va_real = [i for i in va_ids if clips[i]["real"]]
log(f"패치 {len(PAT):,}개 ({PAT.nbytes / 1e9:.2f} GB) · 학습 쌍 {len(ty):,} (비명 {int(ty.sum()):,}) · 검증 쌍 {len(vy):,} · "
    f"검증 클립 {len(va_real)} (비명 {sum(clips[i]['target'] for i in va_real)}) · 준비 {time.time() - T0:.0f}s")

ref = orig_logit.predict(PAT[:64], verbose=0)
fold_diff = float(np.abs(ref - folded.predict(PAT[:64], verbose=0)).max())
log(f"BN 접기 확인 : logit 최대 차 {fold_diff:.2e}")

# ---------------------------------------------------------------- 3. QAT 모델 · 활성값 범위 초기화
q = tfmot.quantization.keras.quantize_model(folded)
calib = PAT[np.random.default_rng(SEED + 3).choice(np.concatenate([np.arange(clips[i]["start"], clips[i]["start"] + clips[i]["n"]) for i in tr_ids]),
                                                     CALIB, replace=False)]
qnames = [l.name for l in folded.layers if isinstance(l, (layers.Conv2D, layers.DepthwiseConv2D))] + ["gap", "logits"]
acts = Model(folded.input, [folded.get_layer(n).output for n in qnames]).predict(calib, batch_size=64, verbose=0)


def set_range(layer, lo, hi):
    for w in layer.weights:
        nm = w.name.split("/")[-1].split(":")[0]
        if nm in ("post_activation_min", "output_min", "quantize_layer_min"):
            w.assign(min(0.0, float(lo)))
        elif nm in ("post_activation_max", "output_max", "quantize_layer_max"):
            w.assign(max(0.0, float(hi)))


set_range(q.get_layer("quantize_layer"), calib.min(), calib.max())
for n, a in zip(qnames, acts):
    set_range(q.get_layer(f"quant_{n}"), a.min(), a.max())
HW = [tf.constant(w) for w in ev.Wt]


def head_logit(s):
    h = tf.nn.relu(s @ HW[0] + HW[1]); h = tf.nn.relu(h @ HW[2] + HW[3])
    return (h @ HW[4] + HW[5])[:, 0]


opt = tf_keras.optimizers.Adam(LR)
SPEC = tf.TensorSpec([None, P.patch_frames, P.patch_bands], tf.float32)


@tf.function(input_signature=[SPEC, SPEC, tf.TensorSpec([None], tf.float32), tf.TensorSpec([None], tf.float32)])
def train_step(xa, xb, y, w):
    n = tf.shape(xa)[0]
    with tf.GradientTape() as tape:
        s = tf.sigmoid(q(tf.concat([xa, xb], 0), training=True))
        z = head_logit((s[:n] + s[n:]) / 2)
        loss = tf.reduce_mean(w * tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=z))
    g = tape.gradient(loss, q.trainable_variables)
    opt.apply_gradients(zip(g, q.trainable_variables))
    return loss


@tf.function(input_signature=[SPEC])
def infer(x):
    return q(x, training=False)


def logits_of(X, bs=256):
    return np.concatenate([infer(X[i:i + bs]).numpy() for i in range(0, len(X), bs)])


def validate():
    """검증 클립 : 창 logit → 시그모이드 → 2창 평균 → head v1 → 클립 판정(0.85 · 연속 3창), 창 쌍 손실."""
    idx = np.concatenate([np.arange(clips[i]["start"], clips[i]["start"] + clips[i]["n"]) for i in va_ids])
    pos = {g: j for j, g in enumerate(idx)}
    s = 1 / (1 + np.exp(-logits_of(PAT[idx])))
    pa = (s[[pos[g] for g in va]] + s[[pos[g] for g in vb]]) / 2
    p = np.clip(ev.head(pa), 1e-7, 1 - 1e-7)
    loss = float(np.mean(vw * -(vy * np.log(p) + (1 - vy) * np.log(1 - p))))
    tp = fp = ns = 0
    for i in va_real:
        c = clips[i]; seq = s[[pos[c["start"] + j] for j in range(c["n"])]]
        pooled = seq.copy(); pooled[1:] = (seq[1:] + seq[:-1]) / 2
        alarm, inside, _ = ev.judge(dict(prob=ev.head(pooled), ev=c["ev"]), THR, K)
        if c["target"]:
            ns += 1; tp += inside
        else:
            fp += alarm
    rec = tp / ns; prec = tp / (tp + fp) if tp + fp else 0.0
    return dict(loss=loss, recall=100 * rec, precision=100 * prec, f1=2 * prec * rec / (prec + rec) if tp else 0.0, tp=tp, fp=fp,
                n_scream=ns, n_normal=len(va_real) - ns)


q(calib[:64], training=True)            # 가중치 양자화 범위(마지막 값) 설정 — 활성값 범위 이동 평균 1회 갱신은 영향 미미
hist = [dict(epoch=0, **validate())]
log(f"[에폭 0 · 범위만 설정] 검증 F1 {hist[0]['f1']:.3f} · R {hist[0]['recall']:.1f} · 오경보 {hist[0]['fp']}/{hist[0]['n_normal']} · 손실 {hist[0]['loss']:.4f}")
best, best_w, best_ep = (round(hist[0]["f1"], 4), -hist[0]["loss"]), q.get_weights(), 0
order, rs = np.arange(len(ty)), np.random.default_rng(SEED + 4)
for ep in range(1, EPOCHS + 1):
    rs.shuffle(order); t0, losses = time.time(), []
    for st, b in enumerate(range(0, len(order), BATCH)):
        j = order[b:b + BATCH]
        losses.append(float(train_step(PAT[ta[j]], PAT[tb[j]], ty[j], tw[j])))
        if (st + 1) % 150 == 0:
            log(f"  에폭 {ep} · {st + 1}/{-(-len(order) // BATCH)} 스텝 · 손실 {np.mean(losses[-150:]):.4f} · {time.time() - t0:.0f}s")
    m = validate(); m.update(epoch=ep, train_loss=float(np.mean(losses)), sec=time.time() - t0); hist.append(m)
    log(f"[에폭 {ep}] 학습 손실 {m['train_loss']:.4f} · 검증 F1 {m['f1']:.3f} · R {m['recall']:.1f} · 오경보 {m['fp']}/{m['n_normal']} · "
        f"손실 {m['loss']:.4f} · {m['sec']:.0f}s")
    if (round(m["f1"], 4), -m["loss"]) > best:
        best, best_w, best_ep = (round(m["f1"], 4), -m["loss"]), q.get_weights(), ep
    elif ep - best_ep >= PATIENCE:
        log("  검증 개선 없음 → 중단"); break
q.set_weights(best_w)
log(f"사용 에폭 {best_ep}")

# ---------------------------------------------------------------- 4. TFLite 변환 (본체 INT8, 입출력 FP32)
cv = tf.lite.TFLiteConverter.from_keras_model(q)
cv.optimizations = [tf.lite.Optimize.DEFAULT]
tfl = cv.convert()
(BASE / "models" / "c4_backbone_logit_qat.tflite").write_bytes(tfl)
it = tf.lite.Interpreter(model_content=tfl, num_threads=4); it.allocate_tensors()
I, O = it.get_input_details()[0], it.get_output_details()[0]
assert list(I["shape"]) == [1, P.patch_frames, P.patch_bands] and I["dtype"] == np.float32 and O["dtype"] == np.float32
ops = {}
for o in it._get_ops_details():
    ops[o["op_name"]] = ops.get(o["op_name"], 0) + 1
n_int8 = sum(d["dtype"] == np.int8 for d in it.get_tensor_details())


def c4_logit(x):
    it.set_tensor(I["index"], x[None]); it.invoke(); return it.get_tensor(O["index"])[0].copy()


kq = logits_of(calib[:32]); tq = np.stack([c4_logit(x) for x in calib[:32]])
conv_diff = float(np.abs(kq - tq).max())
log(f"c4_backbone_logit_qat.tflite {len(tfl) / 1e6:.3f} MB · INT8 텐서 {n_int8}개 · 연산 {ops} · Keras QAT 대비 logit 최대 차 {conv_diff:.4f}")

# ---------------------------------------------------------------- 5. 개발 · 시험 전체 창 점수
evrows = [r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig")) if r["split"] in ("dev", "test")]
seqs, t0 = [], time.time()
for r in evrows:
    y = wavfile.read(audio(r["path"]))[1].astype(np.float32) / 32768.0
    out = []
    for s in range(0, len(y) - W + 1, HOP):
        fe.set_tensor(FI, np.ascontiguousarray(y[s:s + W])); fe.invoke()
        out.append(1 / (1 + np.exp(-c4_logit(fe.get_tensor(FO)[0]))))
    seqs.append(np.asarray(out, np.float32))
np.savez_compressed(BASE / "cache" / "scores_c4_dev_test.npz", paths=np.array([r["path"] for r in evrows]),
                    lens=np.array([len(s) for s in seqs]), scores=np.concatenate(seqs))
log(f"점수 저장 : 클립 {len(evrows)} · 창 {sum(len(s) for s in seqs)} · {time.time() - t0:.0f}s")

# ---------------------------------------------------------------- 6. head INT8 (기록용)
z = np.load(BASE / "cache" / "scores_c4_dev_test.npz")
offs = np.concatenate([[0], np.cumsum(z["lens"])])
pooled = []
for k, p in enumerate(z["paths"]):
    if ev.meta[str(p)]["split"] == "dev":
        s = z["scores"][offs[k]:offs[k + 1]]; pp = s.copy(); pp[1:] = (s[1:] + s[:-1]) / 2; pooled.append(pp)
pooled = np.concatenate(pooled)
rep_h = pooled[np.random.default_rng(SEED + 5).choice(len(pooled), 400, replace=False)]


class Head(tf.Module):
    def __init__(self):
        super().__init__(); self.w = [tf.constant(w) for w in ev.Wt]

    @tf.function(input_signature=[tf.TensorSpec([1, NC], tf.float32)])
    def __call__(self, x):
        h = tf.nn.relu(x @ self.w[0] + self.w[1]); h = tf.nn.relu(h @ self.w[2] + self.w[3])
        return tf.sigmoid(h @ self.w[4] + self.w[5])


hm = Head()
hc = tf.lite.TFLiteConverter.from_concrete_functions([hm.__call__.get_concrete_function()], hm)
hc.optimizations = [tf.lite.Optimize.DEFAULT]; hc.representative_dataset = lambda: ([v[None].astype(np.float32)] for v in rep_h)
hq = hc.convert()
(BASE / "models" / "head_c4_int8.tflite").write_bytes(hq)
hit = tf.lite.Interpreter(model_content=hq); hit.allocate_tensors()
HI, HO = hit.get_input_details()[0]["index"], hit.get_output_details()[0]["index"]


def head_int8(x):
    out = np.empty(len(x), np.float32)
    for i, v in enumerate(x.astype(np.float32)):
        hit.set_tensor(HI, v[None]); hit.invoke(); out[i] = hit.get_tensor(HO)[0, 0]
    return out


# ---------------------------------------------------------------- 7. 정확도 · 점수 일치 · 비교
acc = json.load(open(BASE / "results" / "accuracy.json", encoding="utf-8"))["results"]
res = {}
for kind, hf in (("c4", None), ("c4_hq", head_int8)):
    res[kind] = {}
    for split in ("dev", "test"):
        m = ev.metrics(ev.load("c4", split, hf), THR, K); res[kind][split] = m
        log(f"[{kind:5s} {split:4s}] R {m['recall']:.1f} ({m['tp']}/{m['n_scream']}) P {m['precision']:.1f} F1 {m['f1']:.3f} "
            f"FP {m['fp']}/{m['n_normal']} | 단계 {m['recall_1']:.1f}/{m['recall_2']:.1f}/{m['recall_3']:.1f} "
            f"| 남 {m['recall_남자']:.1f} 여 {m['recall_여자']:.1f} | 구간 밖만 {m['outside_only']}")
for k_ in ("fp32", "c3l", "c3m3"):
    m = acc[k_]["test"]
    log(f"[참고 {k_:5s} test] R {m['recall']:.1f} P {m['precision']:.1f} F1 {m['f1']:.3f} FP {m['fp']} | 단계 {m['recall_1']:.1f}/{m['recall_2']:.1f}/{m['recall_3']:.1f}")

rz = np.load(BASE / "cache" / "scores_fp32_test.npz")
ref_s = {str(p): rz["scores"][o:o + n] for p, o, n in zip(rz["paths"], np.concatenate([[0], np.cumsum(rz["lens"])]), rz["lens"])}
cs, flips, nw = [], 0, 0
for k, p in enumerate(z["paths"]):
    if ev.meta[str(p)]["split"] != "test":
        continue
    a, b = z["scores"][offs[k]:offs[k + 1]], ref_s[str(p)]
    cs.append(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12))
    pa_, pb_ = a.copy(), b.copy(); pa_[1:] = (a[1:] + a[:-1]) / 2; pb_[1:] = (b[1:] + b[:-1]) / 2
    flips += int(np.sum((ev.head(pa_) >= THR) != (ev.head(pb_) >= THR))); nw += len(a)
cs = np.concatenate(cs)
agree = dict(cos_mean=float(cs.mean()), cos_p1=float(np.percentile(cs, 1)), cos_min=float(cs.min()), flip_thr_pct=100 * flips / nw, n_win=nw)
log(f"점수 일치(시험 창 {nw:,}개, FP32 대비) : 코사인 평균 {agree['cos_mean']:.4f} · 하위 1 % {agree['cos_p1']:.4f} · 창 판정 바뀜 {agree['flip_thr_pct']:.2f} %")

sizes = {f: (BASE / "models" / f).stat().st_size / 1e6 for f in ("c3_frontend_fp32.tflite", "c4_backbone_logit_qat.tflite", "head_fp32.tflite",
                                                                  "head_c4_int8.tflite", "yamnet_fp32.tflite")}
deploy_mb = sizes["c3_frontend_fp32.tflite"] + sizes["c4_backbone_logit_qat.tflite"] + sizes["head_fp32.tflite"]
b_mb = sizes["yamnet_fp32.tflite"] + sizes["head_fp32.tflite"]
out = dict(setup=dict(lr=LR, max_epochs=EPOCHS, batch_pairs=BATCH, patience=PATIENCE, calib_windows=CALIB, seed=SEED,
                      head="head_fp32 (v1, 고정)", rule=rule, n_patches=int(len(PAT)), train_pairs=int(len(ty)), train_pos=int(ty.sum()),
                      val_pairs=int(len(vy)), val_clips=len(va_real), class_weight=cw, bn_fold_max_diff=fold_diff),
           history=hist, best_epoch=best_ep, tflite=dict(mb=len(tfl) / 1e6, int8_tensors=int(n_int8), ops=ops, keras_vs_tflite_max_diff=conv_diff),
           sizes_mb=sizes, deploy_mb=deploy_mb, deploy_vs_B_pct=(deploy_mb / b_mb - 1) * 100, results=res, agreement_vs_fp32=agree,
           reference_test={k_: acc[k_]["test"] for k_ in ("fp32", "c3l", "c3m3")}, total_sec=time.time() - T0)
(BASE / "results" / "c4_qat.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
log(f"배포 크기 {deploy_mb:.2f} MB (B 대비 {out['deploy_vs_B_pct']:+.0f} %) · 전체 {time.time() - T0:.0f}s → results/c4_qat.json")
