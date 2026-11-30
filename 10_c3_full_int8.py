"""C3 전체 정수 INT8 PTQ (최적화 전략 문서 2장 설정).
- 대표 데이터 : 개발셋 창 400개 (비명 구간 안 창 200 · 정상 클립 창 200, 소음 단계별 균등) — 시험셋 미사용
- 가중치 INT8(합성곱 채널별) · 활성값 INT8, 입출력은 FP32 유지
- C3s : 전처리(파형 → log-mel 패치)는 FP32 모델로 분리, 합성곱 본체만 정수화
- C3w : 전처리까지 한 그래프로 정수화 시도(정수 커널이 없는 연산은 FP32로 남음)
- C3L / C3LW : 위 두 변형에서 출력 시그모이드를 빼고 logit까지만 INT8, 시그모이드는 FP32로 계산
  (1차 시도 C3s · C3w는 시그모이드 출력이 1/256 간격으로 양자화되어 작은 점수가 0이 됨 → 실패 사례로 보존)
- C3M1 / C3M2 : 층별 양자화 오차 진단(QuantizationDebugger) 결과 layer14만 오차가 정상의 20배 이상 →
  선택적 양자화(혼합 정밀도). M1 = layer14 깊이별 합성곱만 FP32, M2 = layer14 전체 + 평균 풀링 + Dense FP32,
  M3 = layer12~14 + 평균 풀링 + Dense FP32 (활성값 불균형이 큰 마지막 세 블록 — 11_c3_diagnose.py 참조)
- C3A16 : 원인 확인용 — 가중치 INT8 · 활성값 INT16(16×8), logit 출력 + FP32 시그모이드
- head INT8 : C3L 점수의 2창 평균 400개로 head도 정수화(변형 기록용)
산출 : models/c3_frontend_fp32.tflite, c3_backbone_int8.tflite, c3_whole_int8.tflite, head_int8.tflite,
       cache/scores_c3s_dev_test.npz, scores_c3w_dev_test.npz, results/c3_info.json"""
import csv, io, json, shutil, sys, tempfile, time, pathlib
import numpy as np
import tensorflow as tf
from scipy.io import wavfile

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
sys.path.insert(0, str(BASE / "third_party" / "yamnet"))
import params as yparams, yamnet as ylib, features as yfeat   # 공개 YAMNet Keras 구현 (수정 없음)
from tf_keras import Model, layers

W, HOP, SR = 15600, 7800, 16000
rng = np.random.default_rng(20261122)
P = yparams.Params()

# ---------------------------------------------------------------- 1. Keras YAMNet 구성 · 가중치
h5 = pathlib.Path(tempfile.gettempdir()) / "yamnet_course.h5"     # HDF5는 한글 경로를 못 다뤄 ASCII 경로로 복사
shutil.copy(BASE / "third_party" / "yamnet" / "yamnet.h5", h5)
full = ylib.yamnet_frames_model(P)
full.load_weights(str(h5))
inp = layers.Input(shape=(P.patch_frames, P.patch_bands))
preds, _ = ylib.yamnet(inp, P)
backbone = Model(inp, preds)
src = [l for l in full.layers if l.weights]
dst = [l for l in backbone.layers if l.weights]
assert len(src) == len(dst), (len(src), len(dst))
for a, b in zip(src, dst):
    b.set_weights(a.get_weights())


class Frontend(tf.Module):
    @tf.function(input_signature=[tf.TensorSpec([W], tf.float32, name="waveform")])
    def __call__(self, x):
        _, feats = yfeat.waveform_to_log_mel_spectrogram_patches(x, P)   # 15,600 샘플 → [1, 96, 64]
        return feats


class Backbone(tf.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    @tf.function(input_signature=[tf.TensorSpec([1, P.patch_frames, P.patch_bands], tf.float32, name="patch")])
    def __call__(self, x):
        return self.m(x, training=False)                                   # [1, 521]


class Whole(tf.Module):
    def __init__(self, fe, bb):
        super().__init__(); self.fe, self.bb = fe, bb

    @tf.function(input_signature=[tf.TensorSpec([W], tf.float32, name="waveform")])
    def __call__(self, x):
        return self.bb(self.fe(x))


fe, bb = Frontend(), Backbone(backbone)
wh = Whole(fe, bb)
backbone_logit = Model(inp, backbone.layers[-2].output)   # Dense(521) 출력 = 시그모이드 직전 logit
assert backbone.layers[-1].__class__.__name__ == "Activation"
bbl = Backbone(backbone_logit)
whl = Whole(fe, bbl)

# ---------------------------------------------------------------- 2. 대표 데이터 (개발셋 창 400개)
rows = [r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig")) if r["split"] == "dev"]
pool = {(t, s): [] for t in (0, 1) for s in ("1", "2", "3")}
for r in rows:
    y = wavfile.read(audio(r["path"]))[1].astype(np.float32) / 32768.0
    e0, e1 = float(r["event_start"]), float(r["event_end"])
    for s in range(0, len(y) - W + 1, HOP):
        t0, t1 = s / SR, (s + W) / SR
        if r["target"] == "1" and not (t0 >= e0 and t1 <= e1):
            continue                          # 비명 클립은 창 전체가 비명 구간 안에 있을 때만
        pool[(int(r["target"]), r["stage"])].append(y[s:s + W])
rep_wav = []
for t in (1, 0):
    for s, n in zip(("1", "2", "3"), (67, 67, 66)):
        idx = rng.choice(len(pool[(t, s)]), n, replace=False)
        rep_wav += [pool[(t, s)][i] for i in idx]
rep_wav = np.stack(rep_wav)
rep_patch = np.stack([fe(tf.constant(x)).numpy() for x in rep_wav])        # [400, 1, 96, 64]
print(f"대표 데이터 : 창 {len(rep_wav)}개 (비명 200 · 정상 200, 단계별 67/67/66)")


def convert(module, rep=None, fp32=False):
    c = tf.lite.TFLiteConverter.from_concrete_functions([module.__call__.get_concrete_function()], module)
    if not fp32:
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = rep
    return c.convert()


models = {
    "c3_frontend_fp32": convert(fe, fp32=True),
    "c3_backbone_int8": convert(bb, lambda: ([p] for p in rep_patch)),
    "c3_whole_int8": convert(wh, lambda: ([x] for x in rep_wav)),
    "c3_backbone_logit_int8": convert(bbl, lambda: ([p] for p in rep_patch)),
    "c3_whole_logit_int8": convert(whl, lambda: ([x] for x in rep_wav)),
}
# ---- 층별 양자화 오차 진단 + 혼합 정밀도 (logit 본체 기준)
def _mk_conv():                     # 디버거가 변환기를 한 번 쓰면 재사용할 수 없어 매번 새로 만든다
    c = tf.lite.TFLiteConverter.from_concrete_functions([bbl.__call__.get_concrete_function()], bbl)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = lambda: ([p] for p in rep_patch)
    return c


_dbg_data = lambda: ([p] for p in rep_patch[1::4])
dbg = tf.lite.experimental.QuantizationDebugger(converter=_mk_conv(), debug_dataset=_dbg_data)
dbg.run()
with open(BASE / "results" / "c3_layer_stats.csv", "w", newline="") as f:
    dbg.layer_statistics_dump(f)
stats = list(csv.DictReader(open(BASE / "results" / "c3_layer_stats.csv")))
for r in stats:
    r["rmse_scale"] = float(np.sqrt(float(r["mean_squared_error"])) / float(r["scale"]))
deny = {
    "c3_backbone_logit_m1": [r["tensor_name"] for r in stats if "layer14/depthwise" in r["tensor_name"]],
    "c3_backbone_logit_m2": [r["tensor_name"] for r in stats
                             if "layer14" in r["tensor_name"] or r["op_name"] in ("MEAN", "FULLY_CONNECTED")],
    "c3_backbone_logit_m3": [r["tensor_name"] for r in stats
                             if any(f"layer{i}/" in r["tensor_name"] for i in (12, 13, 14))
                             or r["op_name"] in ("MEAN", "FULLY_CONNECTED")],
}
for k, nodes in deny.items():
    d = tf.lite.experimental.QuantizationDebugger(
        converter=_mk_conv(), debug_dataset=_dbg_data,
        debug_options=tf.lite.experimental.QuantizationDebugOptions(denylisted_nodes=nodes))
    models[k] = d.get_nondebug_quantized_model()
    print(f"{k} : FP32로 남긴 노드 {len(nodes)}개")

_c16 = tf.lite.TFLiteConverter.from_concrete_functions([bbl.__call__.get_concrete_function()], bbl)
_c16.optimizations = [tf.lite.Optimize.DEFAULT]
_c16.representative_dataset = lambda: ([p] for p in rep_patch)
_c16.target_spec.supported_ops = [tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
models["c3_backbone_logit_a16"] = _c16.convert()

for k, b in models.items():
    (BASE / "models" / f"{k}.tflite").write_bytes(b)
    print(f"{k}.tflite : {len(b) / 1e6:.3f} MB")


def interp(b):
    it = tf.lite.Interpreter(model_content=b, num_threads=4); it.allocate_tensors()
    return it, it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]


ife, ibb, iwh = interp(models["c3_frontend_fp32"]), interp(models["c3_backbone_int8"]), interp(models["c3_whole_int8"])
ibl, iwl = interp(models["c3_backbone_logit_int8"]), interp(models["c3_whole_logit_int8"])
im1, im2 = interp(models["c3_backbone_logit_m1"]), interp(models["c3_backbone_logit_m2"])
ia16 = interp(models["c3_backbone_logit_a16"])
im3 = interp(models["c3_backbone_logit_m3"])
iref = interp((BASE / "models" / "yamnet_fp32.tflite").read_bytes())


def run(i, x):
    i[0].set_tensor(i[1], x); i[0].invoke(); return i[0].get_tensor(i[2]).copy()


def c3s(x):
    return run(ibb, run(ife, x))[0]


def c3w(x):
    return run(iwh, x)[0]


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def c3l(x):
    return sigmoid(run(ibl, run(ife, x))[0])


def c3lw(x):
    return sigmoid(run(iwl, x)[0])


def c3m1(x):
    return sigmoid(run(im1, run(ife, x))[0])


def c3m2(x):
    return sigmoid(run(im2, run(ife, x))[0])


def c3a16(x):
    return sigmoid(run(ia16, run(ife, x))[0])


def c3m3(x):
    return sigmoid(run(im3, run(ife, x))[0])


# ---------------------------------------------------------------- 3. Keras 구현이 TF Hub 원본과 같은지 확인 (FP32)
chk = rep_wav[::20]
ref = np.stack([run(iref, x)[0] for x in chk])
ker = np.stack([backbone(fe(tf.constant(x)), training=False).numpy()[0] for x in chk])
cos = np.sum(ref * ker, 1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(ker, axis=1))
print(f"Keras 구현 FP32 vs TF Hub 변환 FP32 : 코사인 최소 {cos.min():.6f} · 최대 절대오차 {np.abs(ref - ker).max():.6f}")

# ---------------------------------------------------------------- 4. 개발 · 시험 전체 창 점수 저장
evrows = [r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig")) if r["split"] in ("dev", "test")]
for name, fn in (("c3s", c3s), ("c3w", c3w), ("c3l", c3l), ("c3lw", c3lw), ("c3m1", c3m1), ("c3m2", c3m2), ("c3m3", c3m3), ("c3a16", c3a16)):
    seqs, t0 = [], time.time()
    for r in evrows:
        y = wavfile.read(audio(r["path"]))[1].astype(np.float32) / 32768.0
        seqs.append(np.asarray([fn(y[s:s + W]) for s in range(0, len(y) - W + 1, HOP)], np.float32))
    np.savez_compressed(BASE / "cache" / f"scores_{name}_dev_test.npz", paths=np.array([r["path"] for r in evrows]),
                        lens=np.array([len(s) for s in seqs]), scores=np.concatenate(seqs))
    print(f"{name} : 클립 {len(evrows)} · 창 {sum(len(s) for s in seqs)} · {time.time() - t0:.0f}s")

# ---------------------------------------------------------------- 5. head INT8 (대표 데이터 = C3L 점수 2창 평균 400개)
hw = np.load(BASE / "models" / "head_fp32_weights.npz")
Wt = [hw[f"arr_{i}"] for i in range(6)]
z = np.load(BASE / "cache" / "scores_c3l_dev_test.npz")
dev_idx = [k for k, p in enumerate(z["paths"]) if "개발" in str(p) or "합성_단계별_정상_250" in str(p)]
offs = np.concatenate([[0], np.cumsum(z["lens"])]); sc = z["scores"]
pooled = []
for k in dev_idx:
    s = sc[offs[k]:offs[k + 1]]; p = s.copy(); p[1:] = (s[1:] + s[:-1]) / 2; pooled.append(p)
pooled = np.concatenate(pooled)
rep_h = pooled[rng.choice(len(pooled), 400, replace=False)]


class Head(tf.Module):
    def __init__(self):
        super().__init__()
        self.w = [tf.constant(w) for w in Wt]

    @tf.function(input_signature=[tf.TensorSpec([1, 521], tf.float32)])
    def __call__(self, x):
        h = tf.nn.relu(x @ self.w[0] + self.w[1]); h = tf.nn.relu(h @ self.w[2] + self.w[3])
        return tf.sigmoid(h @ self.w[4] + self.w[5])


hq = convert(Head(), lambda: ([v[None].astype(np.float32)] for v in rep_h))
(BASE / "models" / "head_int8.tflite").write_bytes(hq)
print(f"head_int8.tflite : {len(hq) / 1e3:.0f} KB (FP32 head {(BASE / 'models' / 'head_fp32.tflite').stat().st_size / 1e3:.0f} KB)")

json.dump(dict(rep_windows=len(rep_wav), keras_vs_hub_cos_min=float(cos.min()),
               layer_rmse_scale={r["tensor_name"].split(";")[-1][-60:]: r["rmse_scale"] for r in stats},
               denylisted={k: len(v) for k, v in deny.items()},
               sizes_mb={k: len(b) / 1e6 for k, b in models.items()} | {"head_int8": len(hq) / 1e6}),
          open(BASE / "results" / "c3_info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
