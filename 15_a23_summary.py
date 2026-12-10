"""A23 실측 결과 요약 → results/a23/summary.json
창당 지연 : bench_runs.jsonl 실험군별 첫 측정(B는 마지막 재측정도 함께 기록)
알림 지연 · 피크 메모리 : alarm_*.json 실험군별 메모리 샘플링을 한 가장 긴 측정 (12/8~9 전 실험군 1,000회, C3A16만 100회)
          · 같은 조건 비교용으로 앞 100회 집계도 계산"""
import csv, io, json, sys, pathlib, statistics as st

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
D = BASE / "results" / "a23"
VARS = ["B", "C1", "C2", "C3M3", "C3A16"]

all_runs = [json.loads(l) for l in open(D / "bench_runs.jsonl", encoding="utf-8")]
runs = [x for x in all_runs if "_20261125_" in x["file"]]      # 11/25 본 측정
bench = {}
for v in VARS:
    r = [x for x in runs if x["variant"] == v]
    bench[v] = dict(mean_ms=r[0]["mean_ms"], p95_ms=r[0]["p95_ms"], max_ms=r[0]["max_ms"], set_means=r[0]["set_means"],
                    model_mb=r[0]["model_mb"], file=r[0]["file"])
    if len(r) > 1:
        bench[v]["repeat"] = dict(mean_ms=r[-1]["mean_ms"], p95_ms=r[-1]["p95_ms"], set_means=r[-1]["set_means"], file=r[-1]["file"])
for v in VARS:
    bench[v]["vs_B_pct"] = (bench[v]["mean_ms"] / bench["B"]["mean_ms"] - 1) * 100

# 11/27 추가 회차 : 전체 INT8(C3L, 사후 양자화 — 정확도 미달이지만 C4 QAT와 실행 그래프가 같아 QAT 후 지연의 추정치) · 같은 회차 B 전후 2회 평균 대비
r27 = [x for x in all_runs if "_20261127_" in x["file"]]
bench_1127 = {}
if r27:
    b27 = st.mean(x["mean_ms"] for x in r27 if x["variant"] == "B")
    for x in r27:
        e = bench_1127.setdefault(x["variant"], dict(runs=[]))
        e["runs"].append(dict(mean_ms=x["mean_ms"], p95_ms=x["p95_ms"], max_ms=x["max_ms"], set_means=x["set_means"], file=x["file"]))
        e["model_mb"] = x["model_mb"]
    for v, e in bench_1127.items():
        e["mean_ms"] = st.mean(r["mean_ms"] for r in e["runs"])
        e["vs_B_pct"] = (e["mean_ms"] / b27 - 1) * 100
        e["size_vs_B_pct"] = (e["model_mb"] / bench["B"]["model_mb"] - 1) * 100


def alarm_files(v):
    out = []
    for f in sorted(D.glob(f"alarm_{v}_*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        out.append((f, j))
    return out


alarm = {}
for v in VARS + [x for x in ("C4",) if list(D.glob(f"alarm_{x}_*.json"))]:      # C4는 11/27 추가 측정
    fs = [(f, j) for f, j in alarm_files(v) if j.get("meminfo_peak_rss_mb")]
    f, j = max(fs, key=lambda x: x[1]["trials"])          # 메모리 샘플링을 한 가장 긴 측정
    rows = list(csv.DictReader(open(f.with_suffix(".csv"), encoding="utf-8")))
    d100 = [r for r in rows[:100] if r["result"] == "detected"]
    alarm[v] = dict(file=f.name, trials=j["trials"], measured=j["measured"], missed=j["missed"], unmeasured=j["unmeasured"],
                    mean_ms=j["mean_ms"], sd_ms=j["sd_ms"], p95_ms=j["p95_ms"], max_ms=j["max_ms"], min_ms=j["min_ms"], over_800=j["over_800"],
                    accum_mean_ms=j["accum_mean_ms"], decide_mean_ms=j["decide_mean_ms"], after_input_mean_ms=j["after_input_mean_ms"],
                    peak_rss_mb=j["meminfo_peak_rss_mb"], peak_pss_mb=j["meminfo_peak_pss_mb"], vmhwm_mb=j["vmhwm_mb"],
                    first100=dict(detected=len(d100), mean_ms=st.mean(float(r["alarm_latency_ms"]) for r in d100),
                                  decide_mean_ms=st.mean(float(r["decide_ms"]) for r in d100)))
    if len(rows) >= 1000:
        stages = {}
        for s in "123":
            rr = [r for r in rows if r["stage"] == s]
            stages[s] = 100 * sum(r["result"] == "detected" for r in rr) / len(rr)
        alarm[v]["detect_pct_by_stage"] = stages
        alarm[v]["rep_outcome_identical"] = sum(rows[i]["result"] == rows[i + 500]["result"] for i in range(500))

nomem = [(f, j) for f, j in alarm_files("B") if not j.get("meminfo_peak_rss_mb")]
extra = {}
if nomem:
    f, j = nomem[-1]
    extra["B_no_meminfo_sampling"] = dict(file=f.name, trials=j["trials"], measured=j["measured"], mean_ms=j["mean_ms"],
                                          decide_mean_ms=j["decide_mean_ms"])
check = json.loads((D / "check_probs.json").read_text(encoding="utf-8")) if (D / "check_probs.json").exists() else {}
dev = json.loads((D / "device_info.json").read_text(encoding="utf-8"))
out = dict(device=dev["props"], mem_total_mb=dev["mem_total_mb"], bench=bench, alarm=alarm, check_probs=check, **extra)
if bench_1127:
    out["bench_1127"] = bench_1127
(D / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for v in VARS:
    b, a = bench[v], alarm[v]
    print(f"{v:6s} 창당 {b['mean_ms']:6.2f} ms ({b['vs_B_pct']:+5.1f} %) · 알림 {a['mean_ms']:6.1f} ms ({a['measured']}/{a['trials']}) · "
          f"판정 {a['decide_mean_ms']:5.1f} ms · 피크 RSS {a['peak_rss_mb']:.1f} MB · PSS {a['peak_pss_mb']:.1f} MB")
if "C4" in alarm:
    a = alarm["C4"]
    print(f"C4     알림 {a['mean_ms']:6.1f} ms ({a['measured']}/{a['trials']}) · 판정 {a['decide_mean_ms']:5.1f} ms · "
          f"피크 RSS {a['peak_rss_mb']:.1f} MB · PSS {a['peak_pss_mb']:.1f} MB")
for v, e in bench_1127.items():
    print(f"[11/27] {v:6s} 창당 {e['mean_ms']:6.2f} ms ({e['vs_B_pct']:+5.1f} %, {len(e['runs'])}회) · 크기 {e['model_mb']:.1f} MB ({e['size_vs_B_pct']:+.0f} %)")
