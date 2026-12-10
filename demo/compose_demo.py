"""동작 데모 영상 합성 : 폰 화면 녹화(demo_raw.mp4) + 재생 음원 + 설명 패널 → 1920×1080 · 30 fps H.264/AAC
왼쪽 = 폰 화면 녹화 그대로(편집 · 가속 없음), 오른쪽 = 지금 재생 중인 소리 · 재생 음원 파형과 진행 위치 · 판정 기록 · 촬영 조건.
시각 맞춤 : 녹화 시작 시각(기기 시계) 기준, 첫 경보 화면이 나온 프레임과 앱 기록(LIVE_ALARM)으로 녹화 시작 지연을 보정.
사용 : python demo/compose_demo.py demo/take_<stamp> [출력.mp4]   (ffmpeg : imageio-ffmpeg 또는 환경변수 FFMPEG)"""
import json, os, pathlib, subprocess, sys
import cv2, numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
D = pathlib.Path(__file__).parent
TAKE = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else TAKE / "demo_final.mp4"
try:
    import imageio_ffmpeg
    FF = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FF = os.environ["FFMPEG"]
FPS, W, H = 30, 1920, 1080
SEG = json.loads((D / "segments.json").read_text(encoding="utf-8"))
TM = json.loads((TAKE / "timing.json").read_text(encoding="utf-8"))
audio, SR = sf.read(D / "demo_audio.wav", dtype="float32")
F = lambda n, b=False: ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf" if b else r"C:\Windows\Fonts\malgun.ttf", n)
BG, PANEL, INK, SUB, MUTED = (15, 17, 21), (26, 29, 36), (236, 238, 242), (160, 168, 182), (100, 108, 122)
BLUE, ORANGE, RED, GREEN = (91, 141, 239), (232, 140, 40), (224, 49, 49), (64, 180, 110)

# ── 1. 녹화를 30 fps 고정으로 바꾸고 첫 경보 프레임으로 녹화 시작 지연 보정
cfr = TAKE / "raw_cfr.mp4"
subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(TAKE / "demo_raw.mp4"), "-vf", f"fps={FPS}", "-c:v", "libx264", "-crf", "12", "-an", str(cfr)], check=True)
cap = cv2.VideoCapture(str(cfr)); frames = []
while True:
    ok, fr = cap.read()
    if not ok: break
    frames.append(fr)
cap.release(); n = len(frames); fh, fw = frames[0].shape[:2]
first_alarm_audio_t = TM["alarms_audio_t"][0]
alarm_dev = TM["play_start_dev_ms"] + first_alarm_audio_t * 1000
red_idx = next(i for i, fr in enumerate(frames)                         # 상태 칸 가운데 줄에 경보 빨강(224,49,49)이 넓게 나온 첫 프레임
               if np.mean((fr[: fh // 2, fw // 2 - 40: fw // 2 + 40, 2] > 190) & (fr[: fh // 2, fw // 2 - 40: fw // 2 + 40, 1] < 90)) > 0.05)
lag = (alarm_dev - TM["rec_start_dev_ms"]) / 1000 - red_idx / FPS        # 녹화가 date 뒤 실제로 시작되기까지(초)
a0 = (TM["play_start_dev_ms"] - TM["rec_start_dev_ms"]) / 1000 - lag    # 영상 시각에서 재생 시작
print(f"프레임 {n} · 첫 경보 프레임 {red_idx / FPS:.2f}s · 녹화 지연 {lag:.3f}s · 영상에서 재생 시작 {a0:.2f}s")

# ── 2. 고정 배경(제목 · 파형 · 조건)
PX, PY, PH = 110, 40, 1000                                              # 폰 화면 위치 · 높이
PW = round(fw * PH / fh)
RX = PX + PW + 90                                                       # 오른쪽 패널 왼쪽 끝
WX0, WX1, WY, WHh = RX, W - 90, 520, 150                                # 파형
base = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(base)
d.rounded_rectangle((PX - 14, PY - 14, PX + PW + 14, PY + PH + 14), 36, fill=(40, 44, 52))
d.text((RX, 60), "동작 데모 — 보급형 휴대폰 실시간 비명 탐지", font=F(46, True), fill=INK)
d.text((RX, 128), "Galaxy A23 · 모델 C4 (양자화 인식 학습 INT8, 4.4 MB) · CPU만 사용", font=F(27), fill=SUB)
d.text((RX, 168), "비행기 모드 · 마이크 소리를 0.49초마다 휴대폰 안에서 판정 → 비명이면 경보", font=F(27), fill=SUB)
d.text((RX, 250), "지금 들리는 소리", font=F(24, True), fill=MUTED)
d.text((WX0, WY - 96), "재생 음원 (시험셋 시료, 공장 소음 2단계)", font=F(24, True), fill=MUTED)
dur = SEG["duration_s"]
X = lambda t: WX0 + (WX1 - WX0) * t / dur
col = {"normal": BLUE, "scream": ORANGE, "silence": (70, 76, 88)}
for s in SEG["segments"]:
    if s["kind"] != "silence":
        d.rectangle((X(s["start_s"]), WY, X(s["end_s"]), WY + WHh), fill=(30, 34, 42))
        d.text(((X(s["start_s"]) + X(s["end_s"])) / 2, WY + WHh + 14), "대화" if s["kind"] == "normal" else "비명",
               font=F(24, True), fill=col[s["kind"]], anchor="mt")
nb = int(WX1 - WX0)
env = np.array([np.abs(audio[int(i * len(audio) / nb):int((i + 1) * len(audio) / nb)]).max() for i in range(nb)])
kind_at = lambda t: next((s["kind"] for s in SEG["segments"] if s["start_s"] <= t < s["end_s"]), "silence")
for i, v in enumerate(env):
    h = max(1.0, v * (WHh / 2 - 6)); x = WX0 + i
    d.line((x, WY + WHh / 2 - h, x, WY + WHh / 2 + h), fill=col[kind_at(i / nb * dur)])
d.text((WX0, WY + WHh + 60), "판정 기록", font=F(24, True), fill=MUTED)
d.multiline_text((RX, H - 118), "소리는 휴대폰 스피커로 재생해 같은 휴대폰 마이크로 입력(공기 경로) · 화면은 휴대폰 화면 녹화 그대로\n"
                 "영상의 소리는 재생한 원본 음원 · 판정 규칙 : 2창 평균 확률 ≥ 0.85 가 3번 연속이면 경보",
                 font=F(22), fill=MUTED, spacing=10)

# ── 3. 판정 기록 사건(경보 · 대화 구간 결과)
events = []
for a in TM["alarms_audio_t"]:
    s = next((x for x in SEG["segments"] if x["start_s"] <= a < x["end_s"] + 1.5), None)
    if s and s["kind"] == "scream":
        events.append((a, f"● {a:4.1f}초  비명 감지 — 비명 시작 {a - s['scream_from_s']:.1f}초 뒤", RED))
    else:
        events.append((a, f"● {a:4.1f}초  경보 (비명 아님)", ORANGE))
for s in SEG["segments"]:
    if s["kind"] == "normal" and not any(s["start_s"] <= a < s["end_s"] + 1.5 for a in TM["alarms_audio_t"]):
        events.append((s["end_s"] + 1.5, f"○ {s['start_s']:4.1f}~{s['end_s']:.1f}초  대화 — 경보 없음", GREEN))
events.sort()

# ── 4. 프레임 합성
vw = cv2.VideoWriter(str(TAKE / "composed_noaudio.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for i in range(n):
    t = i / FPS - a0                                                    # 재생 음원 시각
    im = base.copy(); d = ImageDraw.Draw(im)
    ph = Image.fromarray(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)).resize((PW, PH), Image.LANCZOS)
    mask = Image.new("L", (PW, PH), 0); ImageDraw.Draw(mask).rounded_rectangle((0, 0, PW, PH), 26, fill=255)
    im.paste(ph, (PX, PY), mask)
    if t < 0:
        lab, lc = "곧 재생 시작", MUTED
    elif t >= dur:
        lab, lc = "재생 끝", MUTED
    else:
        s = next(x for x in SEG["segments"] if x["start_s"] <= t < x["end_s"])
        lab, lc = s["label"], col[s["kind"]] if s["kind"] != "silence" else SUB
    d.rounded_rectangle((RX, 290, WX1, 380), 18, fill=PANEL)
    d.rectangle((RX, 290, RX + 12, 380), fill=lc)
    d.text((RX + 36, 335), lab, font=F(34, True), fill=INK if lc != MUTED else SUB, anchor="lm")
    if 0 <= t <= dur:
        d.line((X(t), WY - 8, X(t), WY + WHh + 8), fill=INK, width=3)
    for a in TM["alarms_audio_t"]:
        if t >= a:
            d.line((X(a), WY, X(a), WY + WHh), fill=RED, width=4)
            d.text((X(a), WY - 6), "경보", font=F(22, True), fill=RED, anchor="mb")
    y = WY + WHh + 98
    for et, txt, c in events:
        if t >= et:
            d.text((WX0, y), txt, font=F(28, True if c == RED else False), fill=c); y += 44
    vw.write(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
vw.release()

# ── 5. 소리 붙이기(재생 시작 시각에 맞춤) · H.264 / AAC
pad = np.zeros(int(max(a0, 0) * SR), dtype=np.float32)
track = np.concatenate([pad, audio]); L = int(n / FPS * SR)
track = np.pad(track, (0, max(0, L - len(track))))[:L]          # 영상 길이에 맞춰 뒤를 무음으로 채움
sf.write(TAKE / "track.wav", track, SR, subtype="PCM_16")
subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(TAKE / "composed_noaudio.mp4"), "-i", str(TAKE / "track.wav"),
                "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
                "-shortest", "-movflags", "+faststart", str(OUT)], check=True)
(TAKE / "compose.json").write_text(json.dumps(dict(frames=n, first_alarm_frame_s=round(red_idx / FPS, 3), rec_lag_s=round(lag, 3),
                                                   audio_start_in_video_s=round(a0, 3), out=str(OUT)), ensure_ascii=False, indent=1), encoding="utf-8")
for f in ("raw_cfr.mp4", "composed_noaudio.mp4", "track.wav"):
    (TAKE / f).unlink()
print("saved", OUT, f"{n / FPS:.1f}s")
