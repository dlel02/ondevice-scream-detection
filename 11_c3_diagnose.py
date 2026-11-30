"""C3 전체 INT8 손실 원인 진단 → results/c3_diagnosis.json
① FP32 YAMNet 점수 중 1/256(시그모이드 INT8 출력 간격) 미만 비율
② 층별 활성값 분포 : 채널별 최댓값의 중앙값 vs 텐서 전체 최댓값 (텐서 하나에 눈금 하나를 쓰는 INT8에 불리한 정도)"""
import csv, io, json, shutil, sys, tempfile, pathlib
import numpy as np
import tensorflow as tf
from scipy.io import wavfile

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
sys.path.insert(0, str(BASE / "third_party" / "yamnet"))
import params as yparams, yamnet as ylib, features as yfeat
from tf_keras import Model, layers

P = yparams.Params(); W, HOP = 15600, 7800
ref = np.load(BASE / "cache" / "scores_fp32_test.npz")["scores"]
below = float(np.mean(ref < 1 / 256) * 100)

h5 = pathlib.Path(tempfile.gettempdir()) / "yamnet_course.h5"
shutil.copy(BASE / "third_party" / "yamnet" / "yamnet.h5", h5)
full = ylib.yamnet_frames_model(P); full.load_weights(str(h5))
inp = layers.Input(shape=(96, 64)); pr, _ = ylib.yamnet(inp, P)
bb = Model(inp, pr)
for a, b in zip([l for l in full.layers if l.weights], [l for l in bb.layers if l.weights]):
    b.set_weights(a.get_weights())
names = [f"layer{i}/pointwise_conv/relu" for i in range(2, 15)] + ["layer14/depthwise_conv/relu"]
LB = {l.name: l for l in bb.layers}
probe = Model(inp, [LB[n].output for n in names])

rows = [r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig")) if r["split"] == "dev"][::10]
pat = []
for r in rows:
    y = wavfile.read(audio(r["path"]))[1].astype(np.float32) / 32768.0
    for s in range(0, len(y) - W + 1, HOP * 3):
        pat.append(yfeat.waveform_to_log_mel_spectrogram_patches(tf.constant(y[s:s + W]), P)[1].numpy()[0])
outs = probe.predict(np.stack(pat), verbose=0)
act = {}
for n, a in zip(names, outs):
    ch = a.reshape(-1, a.shape[-1])
    act[n] = dict(tensor_max=float(ch.max()), channel_max_median=float(np.median(ch.max(0))),
                  ratio=float(ch.max() / max(np.median(ch.max(0)), 1e-9)), zero_pct=float(np.mean(ch == 0) * 100))
    print(f"{n:28s} 전체 최댓값 {ch.max():7.2f} · 채널 최댓값 중앙값 {np.median(ch.max(0)):6.3f} · 비 {act[n]['ratio']:6.1f}")
print(f"FP32 점수 중 1/256 미만 : {below:.1f} %  (패치 {len(pat)}개)")
json.dump(dict(score_below_1_256_pct=below, n_patches=len(pat), activations=act),
          open(BASE / "results" / "c3_diagnosis.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
