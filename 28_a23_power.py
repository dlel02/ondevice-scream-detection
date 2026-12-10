"""A23 전력 집계 → results/a23/power.json
입력 : 13_a23_measure.py power start/pull 로 회수한 power_*.json · power_log_*.csv · power_<V>_*.csv (가장 최근 회차)
- 실험군별 측정 구간('run' 행)만 사용. USB가 연결된 표본(plugged ≠ 0)은 빼고 개수를 보고
- 평균 전류 · 전압 → 평균 전력(mW) = 평균(|I| × V), 배터리 소모 %/h(잔량), 충전량 카운터 감소(mAh/h)
- 추론에 드는 몫 = 실험군 전력 − IDLE 전력 (IDLE = 같은 실시간 입력 · 같은 화면, 추론만 안 함)
- CPU : 프로세스 CPU 시간 ÷ 측정 시간(코어 1개 기준 %), 창당 실측 판정 시간(실시간 입력 중)
- 실시간 FA/h : 실험군 창 확률을 18_fah.py와 같은 방식(연속 3창 시작마다 1회, 5 s 불응)으로 세고, 고속 판정(PC 캐시 · 기기 stream 결과)과 창 확률 비교
- 불확실성 : 평균 전력 표준오차 = 1분(6표본) 블록 평균의 표준편차 / √블록 수, 휴지 구간(추론 없음) 평균 전력도 기록 — 같은 무추론 조건의 흔들림 확인용
- 충전량 카운터는 A23에서 잔량 %를 용량으로 환산한 값처럼 5 mAh 단위로만 움직여(12/9 확인) 실험군 비교에는 전류 평균을 씀
단위 : 전류 원시값의 크기로 mA / µA 판별(|중앙값| < 20,000 이면 mA), 충전량 카운터는 µAh
사용 : python 28_a23_power.py"""
import csv, io, json, sys, pathlib
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
D = BASE / "results" / "a23"
SR, W, HOP, THR, K, REFR = 16000, 15600, 7800, 0.85, 3, 5.0
KIND = {"B": "fp32", "C1": "fp16", "C2": "dint8", "C3M3": "c3m3", "C4": "c4"}

js = sorted(D.glob("power_2*.json"))
if not js:
    sys.exit("power_*.json 없음 — 13_a23_measure.py power pull 먼저")
meta = json.loads(js[-1].read_text(encoding="utf-8"))
rows = list(csv.DictReader(open(D / meta["log"], encoding="utf-8")))
cur_raw = np.array([float(r["current_now_raw"]) for r in rows if r["phase"] == "run"])
to_ma = 1.0 if np.median(np.abs(cur_raw)) < 20000 else 1e-3
unit = "mA" if to_ma == 1.0 else "µA"


def alarms(p):
    run, last, n = 0, -1e9, 0
    for i, a in enumerate(p >= THR):
        run = run + 1 if a else 0
        if run == K:
            t = (i * HOP + W) / SR
            if t - last > REFR:
                n += 1; last = t
    return n


out = dict(source=js[-1].name, log=meta["log"], variants=meta["variants"], minutes=meta["minutes"], rest_min=meta["rest_min"],
           unplugged_at_start=meta["unplugged_at_start"], brightness=meta["brightness"], current_unit_detected=unit, runs={})
for run in meta["runs"]:
    v = run["variant"]
    rr = [r for r in rows if r["variant"] == v and r["phase"] == "run"]
    ok = [r for r in rr if r["plugged"] == "0"]
    t = np.array([float(r["t_s"]) for r in ok]); i_ma = np.abs(np.array([float(r["current_now_raw"]) for r in ok])) * to_ma
    mv = np.array([float(r["voltage_mv"]) for r in ok]); cc = np.array([float(r["charge_counter_raw"]) for r in ok])
    lv = np.array([float(r["level_pct"]) for r in ok]); tc = np.array([float(r["temp_decic"]) for r in ok]) / 10
    hrs = (t[-1] - t[0]) / 3600 if len(t) > 1 else float("nan")
    res = dict(samples=len(rr), samples_unplugged=len(ok), span_h=round(hrs, 3),
               mean_current_ma=round(float(i_ma.mean()), 1), mean_voltage_mv=round(float(mv.mean()), 0),
               mean_power_mw=round(float((i_ma * mv / 1000).mean()), 1),
               charge_used_mah_per_h=round(float((cc[0] - cc[-1]) / 1000 / hrs), 1) if hrs == hrs else None,
               level_drop_pct_per_h=round(float((lv[0] - lv[-1]) / hrs), 2) if hrs == hrs else None,
               level_start=float(lv[0]), level_end=float(lv[-1]), temp_start_c=float(tc[0]), temp_end_c=float(tc[-1]), temp_max_c=float(tc.max()),
               cpu_util_pct_of_one_core=round(run["cpu_util_pct_of_one_core"], 2), infer_mean_ms=round(run["infer_mean_ms"], 2),
               infer_max_ms=round(run["infer_max_ms"], 1), late_hops=run["late_hops"], wall_s=round(run["wall_s"], 1))
    pw = i_ma * mv / 1000
    blk = pw[: len(pw) // 6 * 6].reshape(-1, 6).mean(1)
    res["power_se_mw"] = round(float(blk.std(ddof=1) / np.sqrt(len(blk))), 1)
    res["power_half_mw"] = [round(float(pw[: len(pw) // 2].mean()), 1), round(float(pw[len(pw) // 2:].mean()), 1)]
    rs = [r for r in rows if r["variant"] == v and r["phase"] == "rest" and r["plugged"] == "0"]
    if rs:
        res["rest_power_mw"] = round(float(np.mean([abs(float(r["current_now_raw"])) * to_ma * float(r["voltage_mv"]) / 1000 for r in rs])), 1)
        res["rest_samples"] = len(rs)
    if run.get("probs_file"):
        r0 = next(csv.DictReader(open(D / run["probs_file"], encoding="utf-8")))
        p = np.array([float(x) for x in r0["probs"].split(";")])
        res["windows"] = len(p)
        res["realtime_alarms"] = alarms(p)
        res["realtime_fa_per_h"] = round(alarms(p) / (len(p) * HOP / SR / 3600), 1)
        ref_f = BASE / "cache" / f"fah_prob_{KIND[v]}_stream_mix.npy"
        if ref_f.exists():                                   # 고속 판정(PC) 창 확률과 비교 — 같은 창 정렬
            ref = np.load(ref_f)[:len(p)]
            res["vs_pc_fast_max_abs_diff"] = float(np.abs(ref - p).max())
            res["vs_pc_fast_decision_agree_pct"] = round(float(((ref >= THR) == (p >= THR)).mean() * 100), 3)
            res["pc_fast_alarms_same_span"] = alarms(ref)
        fah = json.loads((BASE / "results" / "fah.json").read_text(encoding="utf-8"))["results"].get(v, {})
        if fah.get("device_file") and (D / fah["device_file"]).exists():     # 기기 고속 판정(같은 기기 · 같은 모델)과 비교
            for r1 in csv.DictReader(open(D / fah["device_file"], encoding="utf-8")):
                if "mix" in r1["file"]:
                    d = np.array([float(x) for x in r1["probs"].split(";")])[:len(p)]
                    res["vs_device_fast_file"] = fah["device_file"]
                    res["vs_device_fast_max_abs_diff"] = float(np.abs(d - p[:len(d)]).max())
                    res["vs_device_fast_alarms"] = alarms(d)
    out["runs"][v] = res

idle = out["runs"].get("IDLE")
for v, r in out["runs"].items():
    if idle and v != "IDLE":
        r["infer_power_mw"] = round(r["mean_power_mw"] - idle["mean_power_mw"], 1)
        r["infer_power_se_mw"] = round(float(np.hypot(r["power_se_mw"], idle["power_se_mw"])), 1)
b = out["runs"].get("B")
for v, r in out["runs"].items():
    if b and v not in ("IDLE", "B") and b.get("infer_power_mw"):
        r["infer_power_vs_B_pct"] = round(100 * (r["infer_power_mw"] - b["infer_power_mw"]) / b["infer_power_mw"], 1)
        r["total_power_vs_B_pct"] = round(100 * (r["mean_power_mw"] - b["mean_power_mw"]) / b["mean_power_mw"], 1)
(D / "power.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

print(f"전력 ({out['source']}, 전류 단위 {unit}, 측정 {out['minutes']}분 · 휴지 {out['rest_min']}분, 밝기 {out['brightness']})")
for v, r in out["runs"].items():
    s = (f"[{v:4s}] 평균 {r['mean_current_ma']:6.1f} mA × {r['mean_voltage_mv']:.0f} mV → {r['mean_power_mw']:6.1f} ± {r['power_se_mw']} mW"
         f" (전반 {r['power_half_mw'][0]} · 후반 {r['power_half_mw'][1]} · 휴지 {r.get('rest_power_mw')})"
         f" · 잔량 {r['level_start']:.0f}→{r['level_end']:.0f} % ({r['level_drop_pct_per_h']} %/h) · 충전량 {r['charge_used_mah_per_h']} mAh/h"
         f" · CPU {r['cpu_util_pct_of_one_core']} % · 온도 {r['temp_start_c']}→{r['temp_end_c']} ℃ · 표본 {r['samples_unplugged']}/{r['samples']}")
    if "infer_power_mw" in r:
        s += f" · 추론 몫 {r['infer_power_mw']} ± {r['infer_power_se_mw']} mW"
    if "realtime_fa_per_h" in r:
        s += (f" · 실시간 FA/h {r['realtime_fa_per_h']} (고속 판정 같은 구간 {r.get('pc_fast_alarms_same_span')}회, "
              f"창 판정 일치 {r.get('vs_pc_fast_decision_agree_pct')} %, 기기 고속 판정과 확률 최대 차 {r.get('vs_device_fast_max_abs_diff')}) · 판정 {r['infer_mean_ms']} ms · 지연 넘친 구간 {r['late_hops']}")
    print(s)
