"""A23 결과 검증 : 기기에서 계산한 510개 창의 비명 확률을 같은 모델 · 같은 창으로 PC(TFLite)에서 계산한 값과 비교.
기기 측정이 의도한 모델 · 전처리 · 판정 경로로 돌았는지 확인한다(지연 측정값 자체와는 무관).
사용: python 14_a23_check.py   (requirements.txt 환경) → results/a23/check_probs.json"""
import io, json, sys, pathlib
import numpy as np
import tensorflow as tf

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
OUT = BASE / "results" / "a23"
FILES = {"B": ["yamnet_fp32"], "C1": ["yamnet_fp16"], "C2": ["yamnet_dint8"],
         "C3L": ["c3_frontend_fp32", "c3_backbone_logit_int8"], "C3M3": ["c3_frontend_fp32", "c3_backbone_logit_m3"],
         "C4": ["c3_frontend_fp32", "c4_backbone_logit_qat"], "C3A16": ["c3_frontend_fp32", "c3_backbone_logit_a16"]}

wins = np.fromfile(APP / "devdata" / "bench_windows.f32", dtype="<f4").reshape(-1, 15600)[:510]


def interp(n):
    i = tf.lite.Interpreter(model_content=(BASE / "models" / f"{n}.tflite").read_bytes(), num_threads=4)
    i.allocate_tensors()
    return i, i.get_input_details()[0]["index"], i.get_output_details()[0]["index"]


def run(m, x):
    m[0].set_tensor(m[1], x); m[0].invoke(); return m[0].get_tensor(m[2])


head = interp("head_fp32")
res = {}
for v, files in FILES.items():
    dev = sorted(OUT.glob(f"bench_{v}_*.json"))
    if not dev:
        continue
    d = np.array(json.loads(dev[0].read_text(encoding="utf-8"))["probs"])
    ms = [interp(f) for f in files]
    prev, pc = None, []
    for x in wins:
        y = x
        for m in ms:
            y = run(m, y)
        s = y[0]
        if len(files) > 1:                               # 전처리 분리 실험군(C3* · C4)은 logit 출력
            s = 1 / (1 + np.exp(-s))
        p = s if prev is None else (s + prev) / 2
        prev = s
        pc.append(float(run(head, p[None].astype(np.float32))[0, 0]))
    pc = np.array(pc)
    res[v] = dict(max_abs_diff=float(np.abs(pc - d).max()), mean_abs_diff=float(np.abs(pc - d).mean()),
                  decision_agree_pct=float(np.mean((pc >= 0.85) == (d >= 0.85)) * 100))
    print(v, res[v])
(OUT / "check_probs.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
