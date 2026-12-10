"""전 실험군 최종표 · 최종 모델 선정 · 트레이드오프 그래프 (최적화 전략 문서 5장 그대로)
선정 규칙 : 시험셋 재현율 하락 ≤ 1 %p 그리고 FA/h ≤ 1회 그리고 알림 지연 평균 ≤ 800 ms 인 실험군 중 A23 창당 지연이 가장 짧은 것,
           같으면 모델 크기가 작은 것. 성공 여부 : 기준선 B 대비 창당 지연 30 % 이상 단축 · 모델 크기 50 % 이상 절감.
- 재현율 : A23 기기 측정(시험셋 750)이 있으면 그 값, 없으면 PC 값(기기 확률이 PC와 같은지 check_probs로 확인된 실험군만)
- 창당 지연 : B와 같은 회차(11/27)에 잰 값이 있으면 그 값, 없으면 11/25 값. 변화율은 같은 회차 B 대비
- FA/h : A23 기기 1시간 정상 스트림(소음만 · 소음+음성) 중 큰 값으로 판정
- 알림 지연 : 가장 긴 측정(1,000회가 있으면 1,000회)
- 전력 : results/a23/power.json 이 있으면 함께 표에 넣음(선택 지표, 판정에는 쓰지 않음)
산출 : results/final_selection.json · results/final_selection.md · results/figures/tradeoff.png · .svg (+ 덱용 tradeoff_slide, 보고서용 tradeoff_report)
사용 : python 29_final_selection.py   (matplotlib 있는 파이썬)"""
import io, json, sys, pathlib

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
R = BASE / "results"
J = lambda p: json.loads(p.read_text(encoding="utf-8"))
acc, c4q = J(R / "accuracy.json")["results"], J(R / "c4_qat.json")["results"]
summ, dev_acc, fah = J(R / "a23" / "summary.json"), J(R / "a23" / "accuracy_device.json")["variants"], J(R / "fah.json")["results"]
power = J(R / "a23" / "power.json") if (R / "a23" / "power.json").exists() else None

GROUPS = {"B": ("기준선 B (FP32)", "fp32"), "C1": ("C1 FP16 가중치", "fp16"), "C2": ("C2 동적 범위 INT8", "dint8"),
          "C3L": ("C3 전체 INT8 PTQ", "c3l"), "C3M3": ("C3M3 혼합 정밀도", "c3m3"), "C3A16": ("C3A16 활성값 16비트", "c3a16"),
          "C4": ("C4 QAT", "c4")}
b27 = summ["bench_1127"]["B"]["mean_ms"]
rows = {}
for g, (name, kind) in GROUPS.items():
    pc = (c4q["c4"] if g == "C4" else acc[kind])["test"]
    d = dev_acc.get(g, {}).get("device")
    same_prob = summ["check_probs"].get(g, {}).get("decision_agree_pct", 0) >= 99.8 or g == "B"
    rec_src = "A23" if d else ("PC (기기 확률 = PC)" if same_prob else "PC")
    rec = (d or pc)
    if g in summ["bench_1127"]:
        lat, lat_vs, sess = summ["bench_1127"][g]["mean_ms"], summ["bench_1127"][g]["vs_B_pct"], "11/27"
    else:
        lat, lat_vs, sess = summ["bench"][g]["mean_ms"], summ["bench"][g]["vs_B_pct"], "11/25"
    size = (summ["bench_1127"].get(g) or summ["bench"][g])["model_mb"]
    al = summ["alarm"].get(g)
    fh = fah.get(g, {})
    fa_noise, fa_mix = (fh.get("device_noise") or {}).get("fa_per_h"), (fh.get("device_mix") or {}).get("fa_per_h")
    rows[g] = dict(name=name, size_mb=round(size, 2), size_vs_B_pct=round(100 * (size / summ["bench"]["B"]["model_mb"] - 1), 1),
                   latency_ms=round(lat, 2), latency_vs_B_pct=round(lat_vs, 1), latency_session=sess,
                   recall=round(rec["recall"], 1), recall_source=rec_src, recall_pc=round(pc["recall"], 1),
                   stage_recall=[round(rec[f"recall_{s}"], 1) for s in (1, 2, 3)], f1=round(rec["f1"], 3), fp_test=rec["fp"],
                   fa_per_h_noise=fa_noise, fa_per_h_mix=fa_mix,
                   fa_by_stage_noise={k: round(v["fa_per_h"]) for k, v in ((fh.get("device_noise") or {}).get("by_stage") or {}).items()},
                   alarm_mean_ms=round(al["mean_ms"], 1) if al else None, alarm_trials=al["trials"] if al else None,
                   alarm_measured=al["measured"] if al else None, alarm_p95_ms=round(al["p95_ms"], 1) if al else None,
                   alarm_over_800=al["over_800"] if al else None,
                   peak_rss_mb=round(al["peak_rss_mb"], 1) if al and al.get("peak_rss_mb") else None)
    if power and g in power["runs"]:
        p = power["runs"][g]
        rows[g].update(power_mw=p["mean_power_mw"], infer_power_mw=p.get("infer_power_mw"), battery_pct_per_h=p["level_drop_pct_per_h"])

rB = rows["B"]["recall"]
for g, r in rows.items():
    r["recall_drop_pp"] = round(rB - r["recall"], 1)
    fa = max(x for x in (r["fa_per_h_noise"], r["fa_per_h_mix"]) if x is not None) if r["fa_per_h_noise"] is not None else None
    r["fa_per_h_worst"] = fa
    r["ok_recall"] = r["recall_drop_pp"] <= 1.0
    r["ok_fah"] = fa is not None and fa <= 1.0
    r["ok_alarm"] = r["alarm_mean_ms"] is not None and r["alarm_mean_ms"] <= 800
    r["success_latency"] = r["latency_vs_B_pct"] <= -30.0
    r["success_size"] = r["size_vs_B_pct"] <= -50.0

cand = [g for g, r in rows.items() if g != "B" and r["ok_recall"] and r["ok_fah"] and r["ok_alarm"]]
strict = min(cand, key=lambda g: (rows[g]["latency_ms"], rows[g]["size_mb"])) if cand else None
cand_nofa = [g for g, r in rows.items() if g != "B" and r["ok_recall"] and r["ok_alarm"]]
relaxed = min(cand_nofa, key=lambda g: (rows[g]["latency_ms"], rows[g]["size_mb"])) if cand_nofa else None
sel = dict(rule="재현율 하락 ≤ 1 %p · FA/h ≤ 1 · 알림 지연 ≤ 800 ms 중 A23 창당 지연 최소(같으면 크기 작은 것)",
           strict_candidates=cand, strict_choice=strict,
           relaxed_note="FA/h ≤ 1 을 만족하는 실험군이 없어(기준선 B 포함), FA/h 조건을 뺀 나머지 조건으로 고름" if not cand else None,
           relaxed_candidates=cand_nofa, relaxed_choice=relaxed)
(R / "final_selection.json").write_text(json.dumps(dict(selection=sel, groups=rows), ensure_ascii=False, indent=1), encoding="utf-8")

# ---------------------------------------------------------------- 표 (markdown)
ck = lambda x: "✔" if x else "✘"
L = ["# 전 실험군 최종표 · 최종 모델 선정 (29_final_selection.py)", "",
     f"선정 규칙 : {sel['rule']}", "",
     "| 실험군 | 크기 MB (B 대비) | A23 창당 지연 ms (B 대비) | 재현율 % (출처) | 하락 %p | 단계 1/2/3 | 오경보 /250 | FA/h 소음/혼합 | 알림 지연 ms (회) | 피크 RSS MB |"
     + (" 전력 mW (추론 몫) |" if power else ""),
     "|---|---|---|---|---|---|---|---|---|---|" + ("---|" if power else "")]
for g, r in rows.items():
    fa = f"{r['fa_per_h_noise']:.0f} / {r['fa_per_h_mix']:.0f}" if r["fa_per_h_noise"] is not None else "—"
    al = f"{r['alarm_mean_ms']} ({r['alarm_measured']}/{r['alarm_trials']})" if r["alarm_mean_ms"] else "—"
    pw = (f" {r['power_mw']} ({r['infer_power_mw']}) |" if r.get("power_mw") else " — |") if power else ""
    L.append(f"| {r['name']} | {r['size_mb']} ({r['size_vs_B_pct']:+.0f} %) | {r['latency_ms']} ({r['latency_vs_B_pct']:+.1f} %, {r['latency_session']}) | "
             f"{r['recall']} ({r['recall_source']}) | {r['recall_drop_pp']:+.1f} | {' / '.join(map(str, r['stage_recall']))} | {r['fp_test']} | {fa} | {al} | "
             f"{r['peak_rss_mb'] or '—'} |" + pw)
L += ["", "| 실험군 | 재현율 하락 ≤ 1 %p | FA/h ≤ 1 | 알림 지연 ≤ 800 ms | 창당 지연 −30 % | 크기 −50 % |", "|---|---|---|---|---|---|"]
for g, r in rows.items():
    if g != "B":
        L.append(f"| {g} | {ck(r['ok_recall'])} | {ck(r['ok_fah']) if r['fa_per_h_worst'] is not None else '—'} | "
                 f"{ck(r['ok_alarm']) if r['alarm_mean_ms'] else '—'} | {ck(r['success_latency'])} | {ck(r['success_size'])} |")
L += ["", f"- 규칙 그대로의 후보 : {', '.join(cand) or '없음'} → 선정 {strict or '없음'}"]
if not cand:
    L.append(f"- {sel['relaxed_note']} : 후보 {', '.join(cand_nofa)} → **{relaxed}**")
(R / "final_selection.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))

# ---------------------------------------------------------------- 트레이드오프 그래프
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_manager.fontManager.addfont(r"C:\Windows\Fonts\malgun.ttf"); font_manager.fontManager.addfont(r"C:\Windows\Fonts\malgunbd.ttf")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
INK, SUB, GRID, MUTED, ACCENT, FAIL = "#1f1f1f", "#5b6470", "#e3e6eb", "#8c96a3", "#1B50E5", "#c3c8cf"
pick = relaxed if not cand else strict


def draw(stem, figsize=(7.2, 4.6), fs=1.0, title=True, footer=True, msize=18, a16_dy=1.2, rec_lab="재현율 B - 1 %p", dys=None):
    """트레이드오프 그래프. fs = 글자 배율, msize = 점 넓이 배율(MB당). 기본값 = results/figures/tradeoff.png(11/9 원본과 같은 모양)."""
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    xmax = 15.0
    bx, by = rows["B"]["latency_ms"], rows["B"]["recall"]
    ax.axvspan(7.5, bx * 0.7, ymin=0, ymax=1, color="#eef3fb", zorder=0)
    ax.axhline(by - 1.0, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.axvline(bx * 0.7, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(bx * 0.7 - 0.08, 97.2, "창당 지연\n30 % 이상 단축", ha="right", va="top", color=SUB, fontsize=8.5 * fs)
    ax.text(7.62, by - 1.0 + 0.2, rec_lab, ha="left", va="bottom", color=SUB, fontsize=8.5 * fs)
    for g, r in sorted(rows.items(), key=lambda kv: -kv[1]["size_mb"]):      # 큰 점부터 그려 작은 점이 가려지지 않게(B와 C1은 거의 같은 자리)
        x, y, sz = r["latency_ms"], r["recall"], r["size_mb"]
        col = ACCENT if g == pick else (INK if g == "B" else (FAIL if not r["ok_recall"] else MUTED))
        if x > xmax:                                                    # 범위 밖(C3A16) : 오른쪽 끝에 화살표로 표시
            ax.annotate(f"{g} {x:.0f} ms →", xy=(xmax, y), xytext=(xmax - 0.15, y + a16_dy), ha="right", va="bottom", color=SUB, fontsize=8.5 * fs,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
            ax.scatter([xmax], [y], s=sz * msize, color=MUTED, edgecolor="white", linewidth=1.5, zorder=3, clip_on=False)
            continue
        ax.scatter([x], [y], s=sz * msize, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        lab = f"{g}  {sz:.1f} MB" + ("  (선정)" if g == pick else "")
        dx, ha = (0.22, "left") if g not in ("C1",) else (-0.22, "right")
        dy = {"B": -2.0, "C1": 1.4, "C3M3": 0.8, **(dys or {})}.get(g, 0)
        ax.annotate(lab, (x, y), xytext=(x + dx, y + dy), ha=ha, va="center", fontsize=9 * fs, color=INK,
                    fontweight="bold" if g in (pick, "B") else "normal")
    ax.set_xlim(7.5, xmax); ax.set_ylim(78.5, 97.5)
    ax.set_xlabel("A23 창당 추론 지연 (ms) — 왼쪽일수록 빠름", color=SUB, fontsize=10 * fs)
    ax.set_ylabel("시험셋 재현율 (%)", color=SUB, fontsize=10 * fs)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=SUB, labelsize=10 * fs)
    if title:
        ax.set_title("실험군 트레이드오프 (Galaxy A23) · 점 크기 = 모델 크기", loc="left", fontsize=11 * fs, color=INK, fontweight="bold")
    if footer:
        fig.text(0.01, 0.005, footer if isinstance(footer, str) else
                 "재현율은 A23 기기 측정(없으면 PC, 기기 확률 일치 확인). B와 C1은 값이 거의 같아 겹침. C3A16은 122 ms로 범위 밖.",
                 fontsize=7.5 * fs, color=SUB)
    fig.tight_layout(rect=(0, 0.03 if footer else 0, 1, 1))
    (R / "figures").mkdir(exist_ok=True)
    fig.savefig(R / "figures" / f"{stem}.png"); fig.savefig(R / "figures" / f"{stem}.svg")
    plt.close(fig)


draw("tradeoff")                                                        # 기본 (results · 요약용)
draw("tradeoff_slide", figsize=(6.9, 4.45), fs=1.45, title=False,       # 발표 덱용 : 글자 크게, 제목은 슬라이드에
     footer="점 크기 = 모델 크기 · B와 C1은 거의 같은 자리 · C3A16은 122 ms(범위 밖)", msize=26, a16_dy=3.0, dys={"C3M3": -1.0})
draw("tradeoff_report", figsize=(3.35, 2.45), fs=0.74, title=False, footer=False, msize=7, a16_dy=3.0, rec_lab="B -1 %p")   # 보고서 2단 한 칸용
print("그래프 →", R / "figures" / "tradeoff.png", "(+ tradeoff_slide · tradeoff_report)")
