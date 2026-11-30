"""A23 측정용 입력 데이터 준비 → <앱 프로젝트>/devdata/
① bench_windows.f32 : 창당 추론 지연 입력. 07_pc_latency.py와 같은 창 510개(시험셋 rows[::25]), float32 리틀엔디언 [510, 15600]
② clips/ + labels.csv : 알림 지연 입력. 시험 비명 500개의 비명 구간(event_start ~ event_end)만 잘라 낸 16 kHz · 모노 · 16비트 wav
③ eval/ + eval_labels.csv : 기기 정확도 입력. 시험셋 750개 원본 길이 그대로(t001.wav ~ t750.wav)
기기 경로가 ASCII여야 해서 파일명은 c001.wav · t001.wav 식으로 바꾸고, 원래 경로는 labels.csv · eval_labels.csv에 남긴다."""
import csv, io, sys, pathlib
import numpy as np
from scipy.io import wavfile

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
OUT = APP / "devdata"
SR, W, HOP = 16000, 15600, 7800

rows = [r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig")) if r["split"] == "test"]

# ① 창당 지연 입력 (07과 동일)
wins = []
for r in rows[::25]:
    y = wavfile.read(audio(r["path"]))[1].astype(np.float32) / 32768.0
    wins += [y[s:s + W] for s in range(0, len(y) - W + 1, HOP)]
wins = np.stack(wins[:510]).astype("<f4")
OUT.mkdir(parents=True, exist_ok=True)
wins.tofile(OUT / "bench_windows.f32")
print("bench_windows", wins.shape)

# ② 알림 지연 입력
clips = OUT / "clips"
clips.mkdir(exist_ok=True)
sc = [r for r in rows if r["target"] == "1"]
with open(OUT / "labels.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["file", "stage", "gender", "dur_s", "src_path"])
    for i, r in enumerate(sc, 1):
        sr, y = wavfile.read(audio(r["path"]))
        assert sr == SR and y.ndim == 1 and y.dtype == np.int16, r["path"]
        a, b = int(float(r["event_start"]) * SR), int(float(r["event_end"]) * SR)
        name = f"c{i:03d}.wav"
        wavfile.write(clips / name, SR, y[a:b])
        w.writerow([name, r["stage"], {"남자": "M", "여자": "F"}.get(r["gender"], r["gender"]), f"{(b - a) / SR:.3f}",
                    r["path"]])
print("clips", len(sc))

# ③ 기기 정확도 입력 : 시험셋 750개(비명 500 · 정상 250) 원본 길이 그대로, split.csv 순서
ev = OUT / "eval"
ev.mkdir(exist_ok=True)
with open(OUT / "eval_labels.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["file", "target", "stage", "src_path"])
    for i, r in enumerate(rows, 1):
        name = f"t{i:03d}.wav"
        sr, y = wavfile.read(audio(r["path"]))
        assert sr == SR and y.ndim == 1 and y.dtype == np.int16, r["path"]
        wavfile.write(ev / name, SR, y)
        w.writerow([name, r["target"], r["stage"], r["path"]])
print("eval", len(rows))
