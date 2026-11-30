"""TF Hub YAMNet(FP32) → TFLite FP32 / FP16 / 동적 범위 INT8 변환 (입력 15,600 샘플 → 521 점수)."""
import io, sys, pathlib
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
OUT = BASE / "models"
OUT.mkdir(parents=True, exist_ok=True)

yam = hub.load("https://tfhub.dev/google/yamnet/1")


class Win(tf.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    @tf.function(input_signature=[tf.TensorSpec([15600], tf.float32, name="waveform")])
    def __call__(self, x):
        scores, _, _ = self.m(x)
        return scores  # [1, 521]


w = Win(yam)
cf = w.__call__.get_concrete_function()


def convert(kind):
    c = tf.lite.TFLiteConverter.from_concrete_functions([cf], w)
    if kind == "fp16":
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.target_spec.supported_types = [tf.float16]
    elif kind == "dint8":
        c.optimizations = [tf.lite.Optimize.DEFAULT]
    return c.convert()


models = {}
for kind in ("fp32", "fp16", "dint8"):
    b = convert(kind)
    (OUT / f"yamnet_{kind}.tflite").write_bytes(b)
    models[kind] = b
    print(f"yamnet_{kind}.tflite : {len(b) / 1e6:.2f} MB")

# 수치 확인 : 무작위 창 20개에서 TF Hub 원본과 비교
rng = np.random.default_rng(0)
xs = [rng.standard_normal(15600).astype(np.float32) * 0.1 for _ in range(20)]
ref = np.stack([w(tf.constant(x)).numpy()[0] for x in xs])
for kind, b in models.items():
    it = tf.lite.Interpreter(model_content=b)
    it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    out = []
    for x in xs:
        it.set_tensor(i, x); it.invoke(); out.append(it.get_tensor(o)[0].copy())
    out = np.stack(out)
    cos = np.sum(out * ref, 1) / (np.linalg.norm(out, axis=1) * np.linalg.norm(ref, axis=1))
    print(f"{kind}: TF Hub 대비 코사인 최소 {cos.min():.5f} · 최대 절대오차 {np.abs(out - ref).max():.5f}")
