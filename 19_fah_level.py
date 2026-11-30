"""FA/h 보조 분석(PC, B = FP32) : 소음 크기 영향 → results/fah_level_sweep.json
stream_noise.wav의 구간 배율을 되돌린 원래 공장 소음을 전체 RMS 기준 −20 · −30 · −40 · −50 dBFS로 맞춰 같은 규칙으로 경보를 센다.
'구간 배율로 소음을 줄여서 오경보가 늘었는가'를 가르기 위한 분석이다.
사용: python 19_fah_level.py   (requirements.txt 환경)"""
import importlib.util, json, pathlib
import numpy as np
import tensorflow as tf
from scipy.io import wavfile

from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
S = BASE / "data" / "정상스트림"
spec = importlib.util.spec_from_file_location("ev", BASE / "06_evaluate.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
SR, W, HOP, POOL = ev.SR, ev.W, ev.HOP, ev.POOL
acc = json.load(open(BASE / "results" / "accuracy.json", encoding="utf-8"))
THR, K, REFR_S = acc["rule"]["thr"], acc["rule"]["K"], 5.0
info = json.load(open(S / "info.json", encoding="utf-8"))


def alarms(p, refr=REFR_S):
    run, last, out = 0, -1e9, []
    for i, a in enumerate(p >= THR):
        run = run + 1 if a else 0
        if run == K:
            t = (i * HOP + W) / SR
            if t - last > refr:
                out.append(i); last = t
    return out


# 구간 배율 되돌리기 (17_fah_stream.py와 같은 배율 곡선)
y = wavfile.read(S / "stream_noise.wav")[1].astype(np.float64) / 32768
n = len(y); zl = n // 3; zg = [z["gain"] for z in info["zones"]]
g = np.empty(n)
for i in range(3):
    g[i * zl:(i + 1) * zl if i < 2 else n] = zg[i]
r = int(info["zone_ramp_s"] * SR) // 2
for i in (1, 2):
    c = i * zl; g[c - r:c + r] = np.linspace(zg[i - 1], zg[i], 2 * r)
bed = y / g
base = 20 * np.log10(np.sqrt((bed ** 2).mean()))

it = tf.lite.Interpreter(model_content=(BASE / "models" / "yamnet_fp32.tflite").read_bytes(), num_threads=4)
it.allocate_tensors()
I, O = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
res = {}
for tgt in (-20, -30, -40, -50):
    x = np.clip(bed * 10 ** ((tgt - base) / 20), -1, 1)
    x = (np.round(x * 32767) / 32768).astype(np.float32)          # 16비트 wav로 저장했을 때와 같은 양자화
    sc = []
    for s in range(0, len(x) - W + 1, HOP):
        it.set_tensor(I, x[s:s + W]); it.invoke(); sc.append(it.get_tensor(O)[0].copy())
    sc = np.asarray(sc)
    cs = np.vstack([np.zeros((1, sc.shape[1])), np.cumsum(sc, 0)]); idx = np.arange(len(sc)); lo = np.maximum(0, idx - POOL + 1)
    p = ev.head((cs[idx + 1] - cs[lo]) / (idx + 1 - lo)[:, None])
    a = alarms(p)
    res[str(tgt)] = dict(fa_per_h=len(a) / (info["duration_s"] / 3600), window_above_pct=float((p >= THR).mean() * 100), prob_median=float(np.median(p)))
    print(f"소음 전체 {tgt} dBFS : FA/h {res[str(tgt)]['fa_per_h']:.0f} · 임계값 넘는 창 {res[str(tgt)]['window_above_pct']:.1f} % · 확률 중앙 {np.median(p):.3f}")
(BASE / "results" / "fah_level_sweep.json").write_text(json.dumps(dict(
    note="PC B(FP32) : stream_noise의 구간 배율을 되돌린 원래 소음을 전체 RMS 기준 같은 크기로 맞춰 판정", base_dbfs=base, results=res),
    ensure_ascii=False, indent=1), encoding="utf-8")
