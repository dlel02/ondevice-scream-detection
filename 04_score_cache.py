"""split.csv의 클립을 창(15,600 샘플)·이동(7,800 샘플) 단위로 YAMNet TFLite에 넣어 521 점수를 저장.
사용: python 04_score_cache.py <fp32|fp16|dint8|stock> <train,dev,test>"""
import csv, io, sys, time, pathlib
import numpy as np
import tensorflow as tf
from scipy.io import wavfile

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
W, HOP = 15600, 7800
kind, splits = sys.argv[1], sys.argv[2].split(",")
mpath = (BASE / "models" / "yamnet_stock.tflite") if kind == "stock" else BASE / "models" / f"yamnet_{kind}.tflite"

it = tf.lite.Interpreter(model_content=mpath.read_bytes(), num_threads=4)
it.allocate_tensors()
I, O = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]

rows = [r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig")) if r["split"] in splits]
seqs, t0 = [], time.time()
for k, r in enumerate(rows):
    sr, d = wavfile.read(audio(r["path"]))
    assert sr == 16000 and d.ndim == 1
    y = d.astype(np.float32) / 32768.0
    if len(y) < W:
        y = np.pad(y, (0, W - len(y)))
    out = []
    for s in range(0, len(y) - W + 1, HOP):
        it.set_tensor(I, y[s:s + W]); it.invoke(); out.append(it.get_tensor(O)[0].copy())
    seqs.append(np.asarray(out, np.float32))
    if (k + 1) % 250 == 0:
        print(f"  {k + 1}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)

np.savez_compressed(BASE / "cache" / f"scores_{kind}_{'_'.join(splits)}.npz",
                    paths=np.array([r["path"] for r in rows]),
                    lens=np.array([len(s) for s in seqs]), scores=np.concatenate(seqs))
print(f"{kind} {splits}: 클립 {len(rows)} · 창 {sum(len(s) for s in seqs)} · {time.time() - t0:.0f}s")
