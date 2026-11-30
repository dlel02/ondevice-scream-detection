"""직접 녹음 비명 회수 : 녹음 앱(edu.team2.screamrec, 소스 recorder_app/)의 녹음을 PC로 가져와
비명 원음 데이터셋과 같은 구조로 정리 → data/직접녹음_비명/남자/비명_남자 (N).wav · 여자/비명_여자 (N).wav · labels.csv
- 기기 파일 scream_<M|F>_<번호>_<화자>_<날짜_시각>.wav 의 번호를 (N)으로 쓴다(앱이 성별마다 계속 늘리는 번호 — 지운 번호는 다시 안 씀).
  앱을 지웠다 다시 깔아 번호가 겹치면 PC 쪽 다음 빈 번호를 준다(같은 기기 파일은 늘 같은 번호, labels.csv의 device_file로 대응).
- 형식 확인 : WAV · 16 kHz · 모노 · 16비트 PCM이 아니면 복사하지 않고 알림.
- 기기에서 지운 녹음은 PC 사본을 지우지 않고 labels.csv의 on_device = 0 으로 표시만 한다.
사용: python 24_pull_recordings.py"""
import csv, io, re, shutil, subprocess, sys, tempfile, wave, pathlib

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
OUT = BASE / "data" / "직접녹음_비명"
PKG = "edu.team2.screamrec"
REMOTE = f"/sdcard/Android/data/{PKG}/files/recordings"
PULL = pathlib.Path(tempfile.gettempdir()) / "screamrec_pulled"     # adb pull 은 ASCII 경로로 받은 뒤 복사
NAME = re.compile(r"scream_([MF])_(\d+)_([A-Z0-9]+)_(\d{8}_\d{6})\.wav")
GK = {"M": "남자", "F": "여자"}
FIELDS = ["file", "gender", "number", "speaker", "duration_s", "sample_rate", "channels", "bits", "peak_dbfs", "clipped_samples",
          "audio_source", "recorded_at", "device", "device_file", "on_device"]

r = subprocess.run([ADB, "shell", "ls", REMOTE], capture_output=True, text=True, encoding="utf-8", errors="replace")
if r.returncode != 0:
    sys.exit(f"기기에서 녹음 폴더를 읽지 못함 : {r.stderr.strip() or r.stdout.strip()} (휴대폰 연결 · USB 디버깅 확인)")
if PULL.exists():
    shutil.rmtree(PULL)
PULL.mkdir(parents=True)
subprocess.run([ADB, "pull", REMOTE, str(PULL)], check=True, capture_output=True)
src = PULL / "recordings"
info = {}
if (src / "recordings.csv").exists():
    for row in csv.DictReader(open(src / "recordings.csv", encoding="utf-8")):
        info[row["file"]] = row

old = {}
if (OUT / "labels.csv").exists():
    for row in csv.DictReader(open(OUT / "labels.csv", encoding="utf-8-sig")):
        old[row["device_file"]] = row
used = {g: {int(x["number"]) for x in old.values() if x["gender"] == GK[g]} for g in GK}
rows, new, bad = dict(old), 0, []
for x in rows.values():
    x["on_device"] = "0"
for f in sorted(src.glob("*.wav"), key=lambda p: p.name):
    m = NAME.fullmatch(f.name)
    if not m:
        continue
    g, num, spk, stamp = m[1], int(m[2]), m[3], m[4]
    with wave.open(str(f)) as w:
        fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth() * 8); dur = w.getnframes() / w.getframerate()
    if fmt != (16000, 1, 16):
        bad.append((f.name, fmt)); continue
    if f.name in old:
        num = int(old[f.name]["number"])
    elif num in used[g]:
        num = max(used[g]) + 1                       # 재설치 등으로 번호가 겹치면 다음 빈 번호
    used[g].add(num)
    rel = f"{GK[g]}/비명_{GK[g]} ({num}).wav"
    dst = OUT / rel
    if not dst.exists() or dst.stat().st_size != f.stat().st_size:
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst); new += f.name not in old
    d = info.get(f.name, {})
    rows[f.name] = dict(file=rel, gender=GK[g], number=num, speaker=spk, duration_s=f"{dur:.3f}", sample_rate=fmt[0], channels=fmt[1], bits=fmt[2],
                        peak_dbfs=d.get("peak_dbfs", ""), clipped_samples=d.get("clipped_samples", ""), audio_source=d.get("audio_source", ""),
                        recorded_at=d.get("recorded_at", f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}:{stamp[13:]}"),
                        device=d.get("device", ""), device_file=f.name, on_device="1")

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "labels.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader()
    w.writerows(sorted(rows.values(), key=lambda x: (x["gender"], int(x["number"]))))
on = [x for x in rows.values() if x["on_device"] == "1"]
gone = [x for x in rows.values() if x["on_device"] == "0"]
clip = [x for x in on if x["clipped_samples"] not in ("", "0")]
print(f"기기 녹음 {len(on)}개 (남 {sum(x['gender'] == '남자' for x in on)} · 여 {sum(x['gender'] == '여자' for x in on)} · "
      f"화자 {len({x['speaker'] for x in on})}명 · 총 {sum(float(x['duration_s']) for x in on) / 60:.1f}분) · 새로 받음 {new}개 → {OUT}")
if clip:
    print(f"클리핑 있는 녹음 {len(clip)}개 : " + ", ".join(x["file"] for x in clip))
if gone:
    print(f"기기에서 지워졌지만 PC에 남아 있는 녹음 {len(gone)}개 : " + ", ".join(x["file"] for x in gone))
if bad:
    print("형식이 달라 복사하지 않음 : " + ", ".join(f"{n} {fmt}" for n, fmt in bad))
