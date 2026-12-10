"""동작 데모 녹화 : A23 측정 앱 live 모드(마이크 → C4 판정)를 띄우고 demo_audio.wav를 재생하며 폰 화면을 녹화한다.
재생 방식
  기본(폰 스피커) : 앱이 같은 폰 스피커로 재생 → 소리가 공기를 거쳐 폰 마이크로 들어간다. 재생 시각을 기기 시계로 기록.
  --pc            : PC 스피커로 재생(폰을 스피커 가까이 둘 것). 기기 · PC 시계 차를 adb로 재서 맞춘다.
판정은 어느 경우든 폰 안에서만 한다(비행기 모드).
산출 : demo/take_<stamp>/ (demo_raw.mp4 화면 녹화 · live_log.csv 창별 판정 · timing.json 시각 · summary.json 구간별 결과)
사용 : python demo/record_demo.py [--rehearse] [--pc] [--vol 80]     (--rehearse : 화면 녹화 없이 재생 · 판정만)"""
import csv, json, pathlib, re, subprocess, sys, time

sys.stdout.reconfigure(encoding="utf-8")
D = pathlib.Path(__file__).parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from config import ADB  # adb 경로는 config.py
PKG = "edu.team2.acousticbench"
VARIANT = "C4"
REHEARSE, PC = "--rehearse" in sys.argv, "--pc" in sys.argv
VOL = int(sys.argv[sys.argv.index("--vol") + 1]) if "--vol" in sys.argv else 80
SEG = json.loads((D / "segments.json").read_text(encoding="utf-8"))
LEAD_MS, TAIL = 6000, 4.0                                   # 앱 시작 뒤 재생까지 · 재생 끝 뒤 녹화 종료까지
REC_AFTER = 1.5                                             # 앱 시작 뒤 녹화 시작까지(초)


def adb(*a, **k):
    return subprocess.run([ADB, *a], capture_output=True, text=True, encoding="utf-8", errors="replace", **k).stdout


def offset_ms():
    """기기 시계 − PC 시계(ms). adb 왕복 중간 시각 기준, 3회 중앙값."""
    v = []
    for _ in range(3):
        t0 = time.time(); ns = int(adb("shell", "date +%s%N").strip()); t1 = time.time()
        v.append(ns / 1e6 - (t0 + t1) / 2 * 1000)
    return sorted(v)[1]


stamp = time.strftime("%Y%m%d_%H%M%S")
out = D / (("rehearse_" if REHEARSE else "take_") + stamp); out.mkdir()
adb("shell", "input", "keyevent", "KEYCODE_WAKEUP"); adb("shell", "wm", "dismiss-keyguard")
adb("shell", "pm", "grant", PKG, "android.permission.RECORD_AUDIO")
ddir = f"/sdcard/Android/data/{PKG}/files/demo"
adb("shell", "mkdir", "-p", ddir); adb("push", str(D / "demo_audio.wav"), f"{ddir}/demo_audio.wav")
adb("shell", "am", "force-stop", PKG); time.sleep(1)
adb("logcat", "-c")
extra = [] if PC else ["--es", "play", "demo_audio.wav", "--ei", "lead_ms", str(LEAD_MS), "--ei", "vol_pct", str(VOL)]
adb("shell", "am", "start", "-n", f"{PKG}/.MainActivity", "--es", "mode", "live", "--es", "variant", VARIANT, "--ei", "minutes", "5", *extra)
time.sleep(REC_AFTER)
rec, rec_start_dev = None, None
if not REHEARSE:
    limit = int(LEAD_MS / 1000 - REC_AFTER + SEG["duration_s"] + TAIL + 1)
    rec = subprocess.Popen([ADB, "shell", f"date +%s%N; screenrecord --size 848x1888 --time-limit {limit} --bit-rate 12000000 /sdcard/Download/demo_raw.mp4"],
                           stdout=subprocess.PIPE, text=True)
    rec_start_dev = int(rec.stdout.readline().strip()) / 1e6
if PC:
    import winsound
    off = offset_ms()
    time.sleep(max(0.0, LEAD_MS / 1000 - REC_AFTER - 0.5))
    t_play = time.time(); winsound.PlaySound(str(D / "demo_audio.wav"), winsound.SND_FILENAME)
    play_dev = t_play * 1000 + off
    time.sleep(TAIL)
else:
    off = None
    t_end = time.time() + LEAD_MS / 1000 + SEG["duration_s"] + 15
    while time.time() < t_end and "LIVE_PLAY_END" not in adb("logcat", "-d", "-s", "ACOUSTIC_BENCH:I"):
        time.sleep(2)
    time.sleep(TAIL)
if rec is not None:
    rec.wait(timeout=90)
    adb("pull", "/sdcard/Download/demo_raw.mp4", str(out / "demo_raw.mp4"))
    adb("shell", "rm", "/sdcard/Download/demo_raw.mp4")
log = adb("logcat", "-d", "-s", "ACOUSTIC_BENCH:I")
(out / "logcat.txt").write_text(log, encoding="utf-8")
if not PC:
    play_dev = int(re.search(r"LIVE_PLAY_START wall_ms=(\d+)", log).group(1))
rows = []
for m in re.finditer(r"LIVE t=([\d.]+) p=([\d.]+) lvl=(-?[\d.]+) ms=([\d.]+) alarm=(\d) wall_ms=(\d+)", log):
    t, p, lvl, ms, al, wall = m.groups()
    rows.append(dict(t_app=float(t), audio_t=round((int(wall) - play_dev) / 1000, 3), prob=float(p), level_dbfs=float(lvl),
                     infer_ms=float(ms), alarm=int(al), wall_ms=int(wall)))
alarms = [round((int(w) - play_dev) / 1000, 3) for w in re.findall(r"LIVE_ALARM n=\d+ t=[\d.]+ wall_ms=(\d+)", log)]
with open(out / "live_log.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
timing = dict(variant=VARIANT, source="pc_speaker" if PC else "phone_speaker", vol_pct=None if PC else VOL,
              offset_dev_minus_pc_ms=None if off is None else round(off, 1), play_start_dev_ms=round(play_dev, 1),
              rec_start_dev_ms=rec_start_dev, tail_s=TAIL, alarms_audio_t=alarms)
(out / "timing.json").write_text(json.dumps(timing, ensure_ascii=False, indent=1), encoding="utf-8")
summ = []
for s in SEG["segments"]:
    w = [r for r in rows if s["start_s"] <= r["audio_t"] - 0.975 / 2 < s["end_s"]]       # 창 가운데 시각이 구간 안
    a = [x for x in alarms if s["start_s"] <= x < s["end_s"] + 1.5]                       # 경보는 구간 끝 뒤 1.5초까지 그 구간 몫
    summ.append(dict(label=s["label"], kind=s["kind"], start_s=s["start_s"], end_s=s["end_s"], windows=len(w),
                     max_prob=round(max([r["prob"] for r in w], default=0), 3),
                     mean_level=round(sum(r["level_dbfs"] for r in w) / max(len(w), 1), 1), alarms=a))
(out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
for s in summ:
    print(f"{s['start_s']:5.1f}~{s['end_s']:5.1f}s {s['kind']:7s} 창 {s['windows']:3d} · 최대 확률 {s['max_prob']:.2f} · 입력 {s['mean_level']:.0f} dBFS · 경보 {s['alarms']} | {s['label']}")
print("기타 경보(재생 구간 밖):", [x for x in alarms if not any(s['start_s'] <= x < s['end_s'] + 1.5 for s in summ)])
print("→", out)
