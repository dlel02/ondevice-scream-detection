"""FA/h(시간당 오경보) 측정용 1시간 정상 스트림 2개 → data/정상스트림/ , 기기용 사본 → <앱 프로젝트>/devdata/fah/
- 바닥 소음 : 136-2 극한 소음(공장 기타소리) 중 말소리가 없는 소음 파일(NS)을 무작위 순서로 이어 붙여 3,600 s.
  학습 · 개발 · 시험 합성에 쓰지 않은 녹음이다. 말소리 거르기 = YAMNet(FP32) 'Speech'(클래스 0) 점수 ≥ 0.5인 창이 하나라도 있으면 제외.
  비명처럼 들리는 기계음은 거르지 않는다(그런 소리가 오경보 원인이면 그대로 측정해야 하므로).
- 녹음 세션 분할 : 파일명의 세션(예 709_221107)을 시드로 섞어 앞에서부터 '스트림용'으로 묶되, 합계 ≥ 70분 · 3세션 이상이 되면 멈추고
  나머지는 'head 학습용'(20_head_v2.py)으로 둔다 → data/정상스트림/noise_split.csv. 스트림은 스트림용 세션 파일로만 만든다.
- 음성 삽입 : 시험셋 정상 음성 원음 250개를 각 1회 넣는다(전체의 약 25 %). 단계 · 목표 SNR은 시험셋 정상 250개와 같은 값
  (data/시험_정상_250/metadata.csv), SNR 기준은 그 음성이 놓인 구간의 소음 RMS(시험셋 합성과 같은 방식 : 소음 고정 + 음성 gain 조정).
- 단계 구간 : 1시간을 20분씩 1 · 2 · 3단계 구간으로 나누고 각 구간에 그 단계 음성만 무작위 간격(최소 2 s)으로 넣는다.
  공장 소음(−20 dBFS 안팎) 위에 1단계 SNR(20~30 dB) 음성을 얹으면 음성이 최대 29배 넘치므로, 시험셋이 클립마다 최댓값을 맞춘 것처럼
  구간마다 한 배율로 줄여 넘침을 막는다(구간 안에서는 소음 크기 고정, 구간 경계 2 s는 배율을 서서히 바꿈).
- stream_noise.wav = 바닥 소음만, stream_mix.wav = 같은 바닥 소음 + 음성. 두 파일은 음성 유무만 다르다(같은 구간 배율 적용).
사용: python 17_fah_stream.py   (requirements.txt 환경)"""
import csv, glob, io, json, math, random, shutil, sys, pathlib, warnings
import numpy as np
import tensorflow as tf
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore", category=wavfile.WavFileWarning)
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
OUT = BASE / "data" / "정상스트림"
DEV = APP / "devdata" / "fah"
SR, W, HOP = 16000, 15600, 7800
LEN_S, MIN_GAP_S, XFADE_S, ZONE_RAMP_S, ZONE_MARGIN_S = 3600.0, 2.0, 0.05, 2.0, 3.0
SPEECH, SPEECH_THR, SPEECH_MAX_RATIO = 0, 0.5, 0.0      # 'Speech' ≥ 0.5 창 비율이 0인 파일만 사용
SPLIT_SEED, STREAM_MIN_MIN, STREAM_MIN_SESSIONS = 20261126, 70.0, 3
rng = random.Random(20261126)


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


def rms(a):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64))))) if a.size else 0.0


# ① 말소리 없는 소음 파일 고르기 (이미 계산한 noise_filter.csv가 있으면 그대로 쓴다)
OUT.mkdir(parents=True, exist_ok=True)
if (OUT / "noise_filter.csv").exists():
    cand = list(csv.DictReader(open(OUT / "noise_filter.csv", encoding="utf-8-sig")))
    for c in cand:
        c["sec"], c["speech_ratio"], c["keep"] = float(c["sec"]), float(c["speech_ratio"]), int(c["keep"])
else:
    it = tf.lite.Interpreter(model_content=(BASE / "models" / "yamnet_fp32.tflite").read_bytes(), num_threads=4)
    it.allocate_tensors()
    I, O = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    files = sorted(glob.glob(str(NOISE_DIR / "*_NS.wav")))
    print("소음 파일(NS)", len(files))
    cand = []
    for k, f in enumerate(files):
        x = read_mono(f)
        sp = []
        for s in range(0, len(x) - W + 1, HOP):
            it.set_tensor(I, x[s:s + W]); it.invoke(); sp.append(it.get_tensor(O)[0][SPEECH])
        ratio = float(np.mean(np.asarray(sp) >= SPEECH_THR)) if sp else 1.0
        cand.append(dict(file=pathlib.Path(f).name, sec=round(len(x) / SR, 3), speech_ratio=round(ratio, 4), keep=int(ratio <= SPEECH_MAX_RATIO)))
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(files)}")
    with open(OUT / "noise_filter.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(cand[0])); w.writeheader(); w.writerows(cand)
keep = [c for c in cand if c["keep"]]
print(f"말소리 없는 소음 {len(keep)}개 · {sum(c['sec'] for c in keep) / 3600:.2f} h (전체 {len(cand)}개 · {sum(c['sec'] for c in cand) / 3600:.2f} h)")

# 녹음 세션 분할 : 스트림용 / head 학습용
session = lambda name: "_".join(name.split("_")[2:4])
ses_min = {}
for c in keep:
    ses_min[session(c["file"])] = ses_min.get(session(c["file"]), 0.0) + c["sec"] / 60
order_s = sorted(ses_min); random.Random(SPLIT_SEED).shuffle(order_s)
stream_ses, tot = [], 0.0
for s in order_s:
    if tot >= STREAM_MIN_MIN and len(stream_ses) >= STREAM_MIN_SESSIONS:
        break
    stream_ses.append(s); tot += ses_min[s]
with open(OUT / "noise_split.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["file", "session", "sec", "role"])
    for c in keep:
        w.writerow([c["file"], session(c["file"]), c["sec"], "stream" if session(c["file"]) in stream_ses else "train"])
train_ses = sorted(set(ses_min) - set(stream_ses))
print(f"스트림용 세션 {stream_ses} {tot:.1f}분 · head 학습용 세션 {train_ses} {sum(ses_min[s] for s in train_ses):.1f}분")

# ② 바닥 소음 3,600 s : 스트림용 세션 파일을 무작위 순서로 이어 붙이고 이음매는 50 ms 교차 페이드
n_total, xf = int(LEN_S * SR), int(XFADE_S * SR)
order = [c for c in keep if session(c["file"]) in stream_ses]; rng.shuffle(order)
bed = np.zeros(n_total, np.float32); pos, bed_log = 0, []
ramp = np.linspace(0, 1, xf, dtype=np.float32)
for c in order:
    if pos >= n_total:
        break
    x = read_mono(NOISE_DIR / c["file"])
    start = max(0, pos - xf) if pos else 0
    if pos:
        x[:xf] *= ramp; bed[start:pos] *= ramp[::-1]
    take = min(len(x), n_total - start)
    bed[start:start + take] += x[:take]
    bed_log.append(dict(start_s=round(start / SR, 3), end_s=round((start + take) / SR, 3), file=c["file"], used_s=round(take / SR, 3)))
    pos = start + take
assert pos >= n_total, "말소리 없는 소음이 1시간보다 적음"
bed_rms = rms(bed)

# ③ 시험셋 정상 음성 250개 삽입 : 단계 s 음성은 s번째 20분 구간에 (단계 · 목표 SNR은 시험셋과 같음)
meta = list(csv.DictReader(open(BASE / "data" / "시험_정상_250" / "metadata.csv", encoding="utf-8-sig")))
nrng = np.random.default_rng(20261126)
zl = n_total // 3
mix, ev = bed.copy(), []
for zi, st in enumerate(("1", "2", "3")):
    z0 = zi * zl + int(ZONE_MARGIN_S * SR); z1 = (zi + 1) * zl - int(ZONE_MARGIN_S * SR)
    vs = [(m, read_mono(m["voice_source"])) for m in meta if m["stage"] == st]
    rng.shuffle(vs)
    free = (z1 - z0) - sum(len(v) for _, v in vs) - (len(vs) + 1) * int(MIN_GAP_S * SR)
    assert free > 0, (st, free)
    gaps = nrng.dirichlet(np.ones(len(vs) + 1)) * free + int(MIN_GAP_S * SR)
    pos = z0
    for (m, v), g in zip(vs, gaps[:-1]):
        a = pos + int(g); b = a + len(v)
        ref = max(rms(bed[a:b]), 0.1 * bed_rms)        # 거의 무음인 구간이면 전체 소음 RMS의 10 %를 하한으로
        snr = float(m["target_snr_db"])
        mix[a:b] += v * (ref * 10 ** (snr / 20) / rms(v))
        ev.append(dict(idx=len(ev) + 1, start_s=round(a / SR, 3), end_s=round(b / SR, 3), stage=st, target_snr_db=snr,
                       bed_rms_ref=round(ref, 6), voice=pathlib.Path(m["voice_source"]).name, test_clip=m["output_file"]))
        pos = b
    assert pos <= z1

# 구간 배율 : 구간 안 최댓값이 0.99를 넘지 않게(두 스트림에 같은 배율, 경계 2 s는 선형으로 바꿈)
zg = [min(1.0, 0.99 / float(np.max(np.abs(mix[zi * zl:(zi + 1) * zl]))), 0.99 / float(np.max(np.abs(bed[zi * zl:(zi + 1) * zl]))))
      for zi in range(3)]
gain = np.empty(n_total, np.float32)
for zi in range(3):
    gain[zi * zl:(zi + 1) * zl if zi < 2 else n_total] = zg[zi]
r = int(ZONE_RAMP_S * SR) // 2
for zi in (1, 2):
    c = zi * zl
    gain[c - r:c + r] = np.linspace(zg[zi - 1], zg[zi], 2 * r, dtype=np.float32)
for name, y in (("stream_noise.wav", bed), ("stream_mix.wav", mix)):
    wavfile.write(OUT / name, SR, (np.clip(y * gain, -1, 1) * 32767).astype(np.int16))
zones = [dict(stage=str(zi + 1), start_s=zi * zl / SR, end_s=((zi + 1) * zl if zi < 2 else n_total) / SR, gain=zg[zi],
              bed_dbfs=20 * math.log10(rms(bed[zi * zl:(zi + 1) * zl]) * zg[zi]),
              voices=sum(e["stage"] == str(zi + 1) for e in ev),
              voice_s=sum(float(e["end_s"]) - float(e["start_s"]) for e in ev if e["stage"] == str(zi + 1))) for zi in range(3)]
for z in zones:
    print(f"단계 {z['stage']} 구간 {z['start_s']:.0f}~{z['end_s']:.0f} s · 배율 {z['gain']:.4f} · 소음 {z['bed_dbfs']:.1f} dBFS · 음성 {z['voices']}개 {z['voice_s']:.0f} s")
v_total = sum(int((float(e["end_s"]) - float(e["start_s"])) * SR) for e in ev)
with open(OUT / "voice_events.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(ev[0])); w.writeheader(); w.writerows(ev)
with open(OUT / "bed_files.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(bed_log[0])); w.writeheader(); w.writerows(bed_log)
info = dict(duration_s=LEN_S, sr=SR, n_windows=(n_total - W) // HOP + 1, stream_sessions=stream_ses, train_sessions=train_ses, zones=zones, zone_ramp_s=ZONE_RAMP_S, bed_files=len(bed_log),
            noise_keep=len(keep), noise_keep_h=sum(c["sec"] for c in keep) / 3600, voices=len(ev),
            voice_s=v_total / SR, voice_ratio=v_total / n_total, min_gap_s=MIN_GAP_S, xfade_s=XFADE_S,
            speech_filter=f"YAMNet FP32 class {SPEECH} >= {SPEECH_THR} ratio <= {SPEECH_MAX_RATIO}", seed=20261126)
(OUT / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

# 기기용 사본 (ASCII 경로)
DEV.mkdir(parents=True, exist_ok=True)
for name in ("stream_noise.wav", "stream_mix.wav"):
    shutil.copy(OUT / name, DEV / name)
(DEV.parent / "fah_labels.csv").write_text("file,kind\nstream_noise.wav,noise\nstream_mix.wav,mix\n", encoding="utf-8")
print(json.dumps(info, ensure_ascii=False))
