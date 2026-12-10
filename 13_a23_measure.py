"""A23 실측 진행 (PC에서 adb로 측정 앱을 구동하고 결과를 회수) → results/a23/
사용:
  python 13_a23_measure.py setup                 # 앱 설치 · 입력 데이터 전송 · 기기 정보 기록
  python 13_a23_measure.py bench B C1 C2 C3M3 C3A16 B   # 실험군마다 새 프로세스로 창당 지연 · 피크 메모리
  python 13_a23_measure.py alarm B [reps=2] [limit=0] [nomem]   # 알림 지연 t2 − t0, 측정 중 dumpsys meminfo 1 s 간격 샘플링
  python 13_a23_measure.py eval B C2              # 기기 정확도 : 시험셋 750개 창별 확률 회수 → 16_a23_accuracy.py로 집계
  python 13_a23_measure.py stream B C2            # FA/h : 1시간 정상 스트림 창별 확률 회수 → 18_fah.py로 집계
  python 13_a23_measure.py eval B C2 h2           # 끝에 h2 : head v2(head_v2_fp32.tflite)로 측정, 결과 이름 eval_Bh2_* · stream_Bh2_*
측정 앱 소스 : android_app/ (config.APP, 다른 위치면 환경 변수 ONDEVICE_APP_DIR)"""
import csv, hashlib, io, json, re, shutil, subprocess, sys, time, pathlib, datetime

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
PKG = "edu.team2.acousticbench"
DEV = f"/sdcard/Android/data/{PKG}/files"
OUT = BASE / "results" / "a23"
PULL = APP / "devdata" / "pulled"          # adb pull 은 ASCII 경로로 받은 뒤 복사


def adb(*a, check=True, timeout=600):
    r = subprocess.run([ADB, *a], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"adb {' '.join(a)} 실패: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def sh(cmd, check=False):
    return adb("shell", cmd, check=check)


def now():
    return datetime.datetime.now().strftime("%H:%M:%S")


def battery():
    s = sh("dumpsys battery")
    g = lambda k: (re.search(rf"\b{k}: (\S+)", s) or [None, None])[1]
    return dict(level=g("level"), temp_c=int(g("temperature") or 0) / 10, powered=g("USB powered") == "true" or g("AC powered") == "true")


def ensure_screen():
    """측정 앱이 화면에 보여야 경보 표시 시각(t2)을 잴 수 있다 : 화면 켜기 · 잠금 해제 시도."""
    sh("input keyevent KEYCODE_WAKEUP")
    sh("wm dismiss-keyguard")
    time.sleep(1)
    w = sh("dumpsys window")
    locked = re.search(r"mKeyguardShowing=true|isKeyguardShowing=true|mDreamingLockscreen=true", w) is not None
    return not locked


def meminfo():
    s = sh(f"dumpsys meminfo {PKG}")
    rss = re.search(r"TOTAL RSS:\s+(\d+)", s); pss = re.search(r"TOTAL PSS:\s+(\d+)", s)
    return (int(rss[1]) / 1024 if rss else None), (int(pss[1]) / 1024 if pss else None)


HEADS = {"": None, "h2": "head_v2_fp32.tflite"}    # 결과 이름 꼬리표 → 앱 head 파일 (eval · stream 모드)


def start(mode, variant, head="", **extra):
    tag = variant + head
    sh(f"am force-stop {PKG}")
    sh(f"rm -f {DEV}/results/{mode}_{tag}.done")
    time.sleep(2)
    args = ["shell", "am", "start", "-W", "-n", f"{PKG}/.MainActivity", "--es", "mode", mode, "--es", "variant", variant]
    if HEADS[head]:
        args += ["--es", "head", HEADS[head], "--es", "tag", tag]
    for k, v in extra.items():
        args += ["--ei", k, str(v)]
    adb(*args)


def wait_done(mode, variant, timeout_s, sample_mem=False):
    t0, samples = time.time(), []
    while time.time() - t0 < timeout_s:
        if sample_mem:
            rss, pss = meminfo()
            samples.append(dict(t=round(time.time() - t0, 1), rss_mb=rss, pss_mb=pss))
        if sh(f"ls {DEV}/results/{mode}_{variant}.done").strip().endswith(".done"):
            return sh(f"cat {DEV}/results/{mode}_{variant}.done").strip(), samples
        if sh(f"ls {DEV}/results/error.txt").strip().endswith("error.txt"):
            raise RuntimeError("앱 오류 : " + sh(f"cat {DEV}/results/error.txt")[:2000])
        time.sleep(1 if sample_mem else 3)
    raise TimeoutError(f"{mode} {variant} {timeout_s}s 안에 끝나지 않음")


def pull(name):
    PULL.mkdir(parents=True, exist_ok=True)
    adb("pull", f"{DEV}/results/{name}", str(PULL / name))
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(PULL / name, OUT / name)
    return OUT / name


def setup():
    apk = APP / "app" / "build" / "outputs" / "apk" / "release" / "app-release.apk"
    print(now(), "설치", apk.stat().st_size / 1e6, "MB"); adb("install", "-r", str(apk), timeout=900)
    sh(f"mkdir -p {DEV}/results")
    sh(f"rm -f {DEV}/results/error.txt")
    dd = APP / "devdata"
    print(now(), "전송 bench_windows.f32 · labels.csv · clips/ (약 190 MB)")
    adb("push", str(dd / "bench_windows.f32"), f"{DEV}/bench_windows.f32", timeout=900)
    adb("push", str(dd / "labels.csv"), f"{DEV}/labels.csv")
    adb("push", str(dd / "clips"), f"{DEV}/", timeout=1800)
    n = sh(f"ls {DEV}/clips | wc -l").strip()
    props = {k: sh(f"getprop {k}").strip() for k in ("ro.product.model", "ro.product.device", "ro.build.version.release",
                                                    "ro.build.version.sdk", "ro.soc.manufacturer", "ro.soc.model", "ro.product.cpu.abi")}
    mem = re.search(r"MemTotal:\s+(\d+)", sh("cat /proc/meminfo"))
    info = dict(props=props, mem_total_mb=int(mem[1]) / 1024 if mem else None, clips_on_device=n, battery=battery(),
                cpu_max_khz=sh("cat /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq").split(), stamp=now())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "device_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


def bench(variants):
    log = OUT / "bench_runs.jsonl"
    for v in variants:
        if not ensure_screen():
            print(now(), "화면 잠금이 해제되지 않음 — 기기 잠금을 풀어 주세요"); return
        time.sleep(20)                                   # 직전 측정 열 식히기
        b0 = battery()
        print(now(), f"[{v}] 시작 · 배터리 {b0['level']} % · {b0['temp_c']} ℃")
        start("bench", v)
        name, _ = wait_done("bench", v, timeout_s=3600)
        r = json.loads(pull(name).read_text(encoding="utf-8"))
        rec = dict(variant=v, file=name, mean_ms=r["mean_ms"], p95_ms=r["p95_ms"], max_ms=r["max_ms"], set_means=r["set_means"],
                   vmhwm_mb=r["vmhwm_mb"], rss_base_mb=r["rss_base_mb"], rss_after_load_mb=r["rss_after_load_mb"], load_ms=r["load_ms"],
                   model_mb=r["model_mb"], battery_before=b0, battery_after=battery())
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(now(), f"[{v}] 평균 {r['mean_ms']:.2f} ms · p95 {r['p95_ms']:.2f} · 최대 {r['max_ms']:.2f} · 세트 "
              + " / ".join(f"{x:.1f}" for x in r["set_means"]) + f" · VmHWM {r['vmhwm_mb']:.1f} MB (적재 전 {r['rss_base_mb']:.1f})")
    sh(f"am force-stop {PKG}")


def alarm(variant, reps=2, limit=0, mem=True):
    if not ensure_screen():
        print(now(), "화면 잠금이 해제되지 않음 — 기기 잠금을 풀어 주세요"); return
    time.sleep(20)
    b0 = battery()
    print(now(), f"[알림 지연 {variant}] 시작 reps={reps} limit={limit} 메모리 샘플링={'예' if mem else '아니오'} · 배터리 {b0['level']} % · {b0['temp_c']} ℃")
    start("alarm", variant, reps=reps, limit=limit)
    stem, samples = wait_done("alarm", variant, timeout_s=4 * 3600, sample_mem=mem)
    pull(stem + ".csv"); r = json.loads(pull(stem + ".json").read_text(encoding="utf-8"))
    with open(OUT / f"{stem}_meminfo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t", "rss_mb", "pss_mb"]); w.writeheader(); w.writerows(samples)
    rs = [s["rss_mb"] for s in samples if s["rss_mb"]]; ps = [s["pss_mb"] for s in samples if s["pss_mb"]]
    r.update(meminfo_samples=len(rs), meminfo_peak_rss_mb=max(rs) if rs else None, meminfo_peak_pss_mb=max(ps) if ps else None,
             battery_before=b0, battery_after=battery())
    (OUT / f"{stem}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(now(), f"[알림 지연 {variant}] 측정 {r['measured']} / {r['trials']} · 미감지 {r['missed']} · 미측정 {r['unmeasured']} · "
          f"평균 {r['mean_ms']:.1f} ms · SD {r['sd_ms']:.1f} · p95 {r['p95_ms']:.1f} · 최대 {r['max_ms']:.1f} · "
          f"피크 RSS {r['meminfo_peak_rss_mb']} MB (VmHWM {r['vmhwm_mb']:.1f})")
    sh(f"am force-stop {PKG}")


def evaluate(variants, head=""):
    """기기 정확도 : 시험셋 750개 창별 비명 확률을 기기에서 계산해 회수(집계는 16_a23_accuracy.py)."""
    apk = APP / "app" / "build" / "outputs" / "apk" / "release" / "app-release.apk"
    print(now(), "재설치(평가 모드 포함)"); adb("install", "-r", str(apk), timeout=900)
    if sh(f"ls {DEV}/eval | wc -l").strip() != "750":
        print(now(), "전송 eval/ 750개 (약 415 MB)")
        adb("push", str(APP / "devdata" / "eval_labels.csv"), f"{DEV}/eval_labels.csv")
        adb("push", str(APP / "devdata" / "eval"), f"{DEV}/", timeout=3600)
    print(now(), "기기 eval 파일 수", sh(f"ls {DEV}/eval | wc -l").strip())
    for v in variants:
        if not ensure_screen():
            print(now(), "화면 잠금이 해제되지 않음 — 기기 잠금을 풀어 주세요"); return
        time.sleep(10)
        print(now(), f"[정확도 {v}{head}] 시작")
        start("eval", v, head)
        name, _ = wait_done("eval", v + head, timeout_s=3 * 3600)
        pull(name)
        print(now(), f"[정확도 {v}{head}] 완료 → {name}")
    sh(f"am force-stop {PKG}")


def stream(variants, head=""):
    """FA/h : 1시간 정상 스트림 2개(소음만 · 소음+음성)의 창별 비명 확률을 기기에서 계산해 회수(집계는 18_fah.py)."""
    apk = APP / "app" / "build" / "outputs" / "apk" / "release" / "app-release.apk"
    print(now(), "재설치(스트림 모드 포함)"); adb("install", "-r", str(apk), timeout=900)
    sh(f"mkdir -p {DEV}/results"); sh(f"rm -f {DEV}/results/error.txt")
    dd = APP / "devdata"
    names = [l.split(",")[0] for l in (dd / "fah_labels.csv").read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
    adb("push", str(dd / "fah_labels.csv"), f"{DEV}/fah_labels.csv")
    sh(f"mkdir -p {DEV}/fah")
    for n in names:
        local = hashlib.md5((dd / "fah" / n).read_bytes()).hexdigest()     # 스트림을 다시 만들면 크기가 같으므로 내용으로 비교
        remote = sh(f"md5sum {DEV}/fah/{n}").split(" ")[0].strip()
        if remote != local:
            print(now(), f"전송 fah/{n} ({(dd / 'fah' / n).stat().st_size / 1e6:.0f} MB)")
            adb("push", str(dd / "fah" / n), f"{DEV}/fah/{n}", timeout=1800)
            assert sh(f"md5sum {DEV}/fah/{n}").split(" ")[0].strip() == local, f"전송 확인 실패 {n}"
    for v in variants:
        if not ensure_screen():
            print(now(), "화면 잠금이 해제되지 않음 — 기기 잠금을 풀어 주세요"); return
        time.sleep(10)
        b0 = battery()
        print(now(), f"[스트림 {v}{head}] 시작 · 배터리 {b0['level']} % · {b0['temp_c']} ℃")
        start("stream", v, head)
        name, _ = wait_done("stream", v + head, timeout_s=3 * 3600)
        pull(name)
        print(now(), f"[스트림 {v}{head}] 완료 → {name}")
    sh(f"am force-stop {PKG}")


def power_start(variants, minutes=60, rest=5):
    """전력 : 앱을 전력 모드로 띄워 둔다. 앱은 USB가 뽑힐 때까지 기다렸다가 실험군마다 휴지 rest분 → minutes분 실시간 구동.
    측정 중에는 adb가 끊기므로 끝난 뒤 USB를 다시 꽂고 'power pull' 로 회수한다(12/8 추가)."""
    apk = APP / "app" / "build" / "outputs" / "apk" / "release" / "app-release.apk"
    print(now(), "재설치(전력 모드 포함)"); adb("install", "-r", str(apk), timeout=900)
    assert sh(f"ls {DEV}/fah/stream_mix.wav").strip().endswith("stream_mix.wav"), "기기에 stream_mix.wav 없음 — stream 명령으로 먼저 전송"
    if not ensure_screen():
        print(now(), "화면 잠금이 해제되지 않음 — 기기 잠금을 풀어 주세요"); return
    sh(f"am force-stop {PKG}"); sh(f"rm -f {DEV}/results/power.done {DEV}/results/error.txt"); time.sleep(2)
    adb("shell", "am", "start", "-W", "-n", f"{PKG}/.MainActivity", "--es", "mode", "power", "--es", "variants", ",".join(variants),
        "--ei", "minutes", str(minutes), "--ei", "rest", str(rest), "--ei", "waitunplug", "1")
    b = battery()
    hours = len(variants) * (minutes + rest) / 60
    print(now(), f"전력 모드 시작 대기 : {' → '.join(variants)} · 각 휴지 {rest}분 + {minutes}분 (약 {hours:.1f}시간) · 배터리 {b['level']} % · {b['temp_c']} ℃")
    print("  ▶ 지금 USB 케이블을 뽑으면 측정이 시작됩니다. 화면이 '측정 완료'가 되면 USB를 다시 꽂고 'python 13_a23_measure.py power pull'.")


def power_pull():
    done = sh(f"cat {DEV}/results/power.done").strip()
    if not done.startswith("["):
        err = sh(f"cat {DEV}/results/error.txt").strip()
        print(now(), "아직 끝나지 않음" + (f" — 앱 오류 : {err[:500]}" if err else "")); return
    for n in json.loads(done):
        pull(n); print(now(), "회수", n)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "power":
        sub = sys.argv[2] if len(sys.argv) > 2 else "pull"
        if sub == "start":
            a = sys.argv[3:]
            nums = [int(x.split("=")[1]) for x in a if "=" in x]
            power_start([x for x in a if "=" not in x] or ["IDLE", "B", "C4"],
                        *(nums[:2]))
        else:
            power_pull()
        sys.exit(0)
    if cmd == "setup":
        setup()
    elif cmd == "bench":
        bench(sys.argv[2:] or ["B", "C1", "C2", "C3M3", "C3A16", "B"])
    elif cmd in ("eval", "stream"):                      # 끝에 h2를 붙이면 head v2로 측정 (예 : eval B C2 h2)
        a = sys.argv[2:]
        head = a.pop() if a and a[-1] in HEADS else ""
        (evaluate if cmd == "eval" else stream)(a or ["B", "C2"], head)
    elif cmd == "alarm":
        alarm(sys.argv[2] if len(sys.argv) > 2 else "B", int(sys.argv[3]) if len(sys.argv) > 3 else 2,
              int(sys.argv[4]) if len(sys.argv) > 4 else 0, mem=not (len(sys.argv) > 5 and sys.argv[5] == "nomem"))
