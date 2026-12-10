"""결과 요약표 생성 : results/*.json → results/SUMMARY.md (README · 보고서의 수치는 이 표 또는 원본 JSON에서 옮긴다)
사용: python 25_results_summary.py"""
import csv, collections, io, json, sys, pathlib

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
R = BASE / "results"
J = lambda p: json.load(open(R / p, encoding="utf-8"))
acc, a0, v2, c4 = J("accuracy.json"), J("a0_compare.json"), J("accuracy_v2.json"), J("c4_qat.json")
agree, a23 = J("score_agreement.json"), J("a23/summary.json")
dev1, dev2 = J("a23/accuracy_device.json"), J("a23/accuracy_device_h2.json")
fah1, fah2, fc = J("fah.json"), J("fah_h2.json"), J("factory_check.json")
MB = lambda *fs: sum((BASE / "models" / f).stat().st_size for f in fs) / 1e6
SIZE = {"fp32": MB("yamnet_fp32.tflite", "head_fp32.tflite"), "fp16": MB("yamnet_fp16.tflite", "head_fp32.tflite"),
        "dint8": MB("yamnet_dint8.tflite", "head_fp32.tflite"),
        "c3l": MB("c3_frontend_fp32.tflite", "c3_backbone_logit_int8.tflite", "head_fp32.tflite"),
        "c3m3": MB("c3_frontend_fp32.tflite", "c3_backbone_logit_m3.tflite", "head_fp32.tflite"),
        "c3a16": MB("c3_frontend_fp32.tflite", "c3_backbone_logit_a16.tflite", "head_fp32.tflite"),
        "c4": MB("c3_frontend_fp32.tflite", "c4_backbone_logit_qat.tflite", "head_fp32.tflite")}
out = []
w = out.append


def row(name, m, extra=""):
    return (f"| {name} | {m['recall']:.1f} | {m['precision']:.1f} | {m['f1']:.3f} | {m['fp']} | "
            f"{m['recall_1']:.1f} / {m['recall_2']:.1f} / {m['recall_3']:.1f} | {m['outside_only']} |{extra}")


w("# 결과 요약표 (자동 생성 : 25_results_summary.py)\n")
w(f"판정 규칙(개발셋에서 F1 최대로 선정, 전 실험군 동일) : 창 2개 평균 → head → 확률 ≥ {acc['rule']['thr']} 인 창이 연속 {acc['rule']['K']}개면 경보\n")
sp = collections.Counter((r["split"], r["target"]) for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig")))
w(f"데이터 분할 : 학습 {sp[('train', '1')] + sp[('train', '0')]} (비명 {sp[('train', '1')]} · 정상 {sp[('train', '0')]}) · "
  f"개발 {sp[('dev', '1')] + sp[('dev', '0')]} (비명 {sp[('dev', '1')]} · 정상 {sp[('dev', '0')]}) · "
  f"시험 {sp[('test', '1')] + sp[('test', '0')]} (비명 {sp[('test', '1')]} · 정상 {sp[('test', '0')]})\n")

w("## 1. 시험셋 정확도 (PC, 시험 750 = 비명 500 + 정상 250)\n")
w("| 실험군 | 재현율 % | 정밀도 % | F1 | 정상 오경보 /250 | 단계 1 / 2 / 3 재현율 % | 구간 밖만 경보 | 크기 MB |")
w("|---|---|---|---|---|---|---|---|")
w(row(f"A0 사전학습 YAMNet 'Screaming' 단독 (규칙 {a0['rule']['thr']:.1e} · 연속 {a0['rule']['K']}창)", a0["test"], " — |"))
for k, name in (("fp32", "A · YAMNet + head (FP32)"), ("fp16", "C1 · FP16 가중치"), ("dint8", "C2 · 동적 범위 INT8"),
                ("c3l", "C3L · 전체 INT8 사후 양자화 (logit 출력)"), ("c3m3", "C3M3 · 혼합 정밀도 (layer12~14 · Dense FP32)"),
                ("c3a16", "C3A16 · 활성값 16비트 · 가중치 8비트")):
    w(row(name, acc["results"][k]["test"], f" {SIZE[k]:.1f} |"))
w(row(f"C4 · 양자화 인식 학습 (에폭 {c4['best_epoch']})", c4["results"]["c4"]["test"], f" {SIZE['c4']:.1f} |"))
w("\nC3 변형 전체(C3s · C3w · C3LW · C3M1 · C3M2 · head INT8)는 results/accuracy.json, C4 학습 기록은 results/c4_qat.json.\n")

w("## 2. 점수 일치 (시험 창 26,740개, FP32 YAMNet 521 점수와의 코사인)\n")
w("| 실험군 | 코사인 평균 | 하위 1 % | 창 판정 바뀜 % |")
w("|---|---|---|---|")
for k, name in (("fp16", "C1"), ("dint8", "C2"), ("c3l", "C3L"), ("c3m3", "C3M3"), ("c3a16", "C3A16")):
    g = agree[k]; w(f"| {name} | {g['cos_mean']:.4f} | {g['cos_p1']:.4f} | {g['flip_thr']:.2f} |")
g = c4["agreement_vs_fp32"]
w(f"| C4 | {g['cos_mean']:.4f} | {g['cos_p1']:.4f} | {g['flip_thr_pct']:.2f} |")
w("\nC4는 비명 판정 손실로 백본을 미세조정해 521 점수가 FP32와 달라진다(비명 판정은 head가 담당).\n")

w(f"## 3. Galaxy A23 실측 ({a23['device']['ro.product.model']}, Android {a23['device']['ro.build.version.release']}, TFLite 2.17 XNNPACK 4 스레드)\n")
w("### 3-1 창당 추론 지연 (워밍업 10 → 100회 × 5세트, 전처리 · YAMNet · 2창 평균 · head 포함)\n")
w("| 실험군 | 11/25 평균 ms | B 대비 | 11/27 평균 ms | B 대비 | 크기 MB |")
w("|---|---|---|---|---|---|")
b27 = a23.get("bench_1127", {})
for v in ("B", "C1", "C2", "C3L", "C3M3", "C3A16", "C4"):
    x, y = a23["bench"].get(v), b27.get(v)
    mb = (x or y)["model_mb"]
    w(f"| {v} | {x['mean_ms']:.2f} | {x['vs_B_pct']:+.1f} % |" if x else f"| {v} | — | — |", )
    out[-1] += (f" {y['mean_ms']:.2f} | {y['vs_B_pct']:+.1f} % |" if y else " — | — |") + f" {mb:.1f} |"
w("\n11/27 값은 같은 회차에 잰 B(측정 앞뒤 평균) 대비. C3L은 정확도 미달 모델이지만 C4와 실행 그래프가 같아 지연 비교용으로 측정.\n")
w("### 3-2 알림 지연 t2 − t0 · 피크 메모리 (알림 지연 측정 중 dumpsys meminfo 1 s 간격)\n")
w("시험 비명 500개 × 2회 반복 = 1,000회(C3A16만 100회). 측정 = 경보가 난 시행, 단계별 감지 % = 단계별 경보 난 시행 비율\n")
w("| 실험군 | 시행 | 측정 | 평균 ms | SD ms | p95 ms | 최대 ms | 800 ms 초과 | 판정 구간 평균 ms | 단계 1 / 2 / 3 감지 % | 두 반복 결과 같음 /500 | 피크 RSS MB | 피크 PSS MB |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for v, a in a23["alarm"].items():
    st_ = a.get("detect_pct_by_stage")
    w(f"| {v} | {a['trials']} | {a['measured']} | {a['mean_ms']:.1f} | {a['sd_ms']:.1f} | {a['p95_ms']:.1f} | {a['max_ms']:.1f} | {a['over_800']} | "
      f"{a['decide_mean_ms']:.1f} | {' / '.join(f'{st_[k]:.1f}' for k in '123') if st_ else '—'} | {a.get('rep_outcome_identical', '—')} | "
      f"{a['peak_rss_mb']:.1f} | {a['peak_pss_mb']:.1f} |")
w("\n### 3-3 기기 정확도 (시험 750을 기기에서 판정)\n")
w("| 실험군 | head | 재현율 % | 정밀도 % | F1 | 정상 오경보 | 단계 1 / 2 / 3 % | PC와 클립 결과 같음 |")
w("|---|---|---|---|---|---|---|---|")
for d, hn in ((dev1, "v1"), (dev2, "v2")):
    for v, x in d["variants"].items():
        m = x["device"]
        w(f"| {v} | {hn} | {m['recall']:.1f} | {m['precision']:.1f} | {m['f1']:.3f} | {m['fp']} | "
          f"{m['recall_1']:.1f} / {m['recall_2']:.1f} / {m['recall_3']:.1f} | {x['device_vs_pc']['clip_outcome_same']}/{x['device_vs_pc']['clips']} |")

w("\n## 4. FA/h (1시간 정상 스트림, A23 기기, 경보 = 연속 3창 묶음 1회 · 5 s 불응)\n")
w(f"스트림 : 136-2 공장 기타소리 중 학습 · 평가에 쓰지 않은 세션 {', '.join(fah1['stream'].get('stream_sessions', []))} 이어 붙임(소음만), "
  f"같은 소음 + 시험셋 정상 음성 250개 삽입(소음 + 음성). 기준 FA/h ≤ 1\n")
w("스트림은 20분씩 단계 1 · 2 · 3 구간(소음 크기 " + " → ".join(f"{z['bed_dbfs']:.1f}" for z in fah1["stream"]["zones"])
  + " dBFS, 단계가 높을수록 시끄러움)으로 이어져 있어 단계별 FA/h = 20분 구간 경보 수 × 3\n")
w("| 실험군 | head | 소음만 FA/h | 단계 1 / 2 / 3 | 소음 + 음성 FA/h | 단계 1 / 2 / 3 | 경보 난 음성 /250 |")
w("|---|---|---|---|---|---|---|")
bs = lambda y: " / ".join(f"{y['by_stage'][k]['fa_per_h']:.0f}" for k in "123") if "by_stage" in y else "—"
for f, hn in ((fah1, "v1"), (fah2, "v2")):
    for v, x in f["results"].items():
        if "device_noise" in x:
            w(f"| {v} | {hn} | {x['device_noise']['fa_per_h']:.0f} | {bs(x['device_noise'])} | {x['device_mix']['fa_per_h']:.0f} | "
              f"{bs(x['device_mix'])} | {x['device_mix']['voices_alarmed']} |")

w("\n## 5. head v2 (136-2 학습용 세션 소음 1시간을 정상 예시로 추가) — PC\n")
w("| 실험군 | 재현율 % | 정밀도 % | F1 | 정상 오경보 /250 | 단계 1 / 2 / 3 재현율 % | 구간 밖만 경보 |")
w("|---|---|---|---|---|---|---|")
for k, name in (("fp32", "B v2 (FP32)"), ("dint8", "C2 v2"), ("fp16", "C1 v2"), ("c3m3", "C3M3 v2")):
    w(row(name, v2["results"][k]["test"]))
r = fc["factory_scream"]["results"]
w(f"\n공장 소음 위 비명 재현율(시험 비명 원음 500 + 스트림 세션 소음) : B v1 {r['B_v1']['recall']:.1f} → v2 {r['B_v2']['recall']:.1f} % · "
  f"C2 v1 {r['C2_v1']['recall']:.1f} → v2 {r['C2_v2']['recall']:.1f} %")
for gk, g in fc["train_session_heldout"].items():
    w(f"\n{g['label']} ({g['minutes']:.0f}분) 시간당 경보 : v1 {g['results']['v1']['fa_per_h']:.1f} → v2 {g['results']['v2']['fa_per_h']:.1f}")
w("\n## 6. 전력 (A23, 1시간 소음 + 음성 스트림 실시간 구동, 충전 분리, 화면 밝기 50 %)\n")
if (R / "a23" / "power.json").exists():
    pw = J("a23/power.json")
    w(f"측정 {pw['minutes']}분 · 실험군 사이 휴지 {pw['rest_min']}분 · 전류 단위 {pw['current_unit_detected']} · 추론 순증 = 실험군 − IDLE(추론 없이 같은 조건)\n")
    w("| 실험군 | 평균 전류 mA | 평균 전력 mW (± 표준오차) | 휴지 5분 전력 mW | 추론 순증 mW | 순증 B 대비 | 잔량 %/h | CPU % (1코어 기준) | 실시간 판정 ms | 온도 ℃ (시작→끝) | 실시간 FA/h | 지연 넘친 구간 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for v, x in pw["runs"].items():
        g = lambda k, f="{}": f.format(x[k]) if x.get(k) is not None else "—"
        inf = f"{x['infer_power_mw']} ± {x['infer_power_se_mw']}" if x.get("infer_power_mw") is not None else "—"
        w(f"| {v} | {g('mean_current_ma')} | {x['mean_power_mw']} ± {x['power_se_mw']} | {g('rest_power_mw')} | {inf} | {g('infer_power_vs_B_pct', '{:+.1f} %')} | "
          f"{g('level_drop_pct_per_h')} | {g('cpu_util_pct_of_one_core')} | {g('infer_mean_ms') if v != 'IDLE' else '—'} | "
          f"{x['temp_start_c']:.1f}→{x['temp_end_c']:.1f} | {g('realtime_fa_per_h', '{:.0f}')} | {g('late_hops')} |")
    w("\n- 측정 순서 IDLE → B → C4 한 회차(반복 · 순서 바꿈 없음). 표준오차는 1분 블록 평균 기준, 추론 순증의 표준오차는 두 평균의 오차 합성")
    w("- 휴지 5분(추론 없음) 전력이 650~690 mW로 흔들려, 추론 순증 차이(약 30 mW)는 방향은 분명하나 감소 폭(%)은 대략적인 값")
    w("- 충전량 카운터는 잔량 %를 용량으로 환산한 값처럼 5 mAh 단위로만 움직여 B와 C4를 구분하지 못함 → 전류 평균으로 비교")
    w("- 실시간 FA/h는 고속 판정 FA/h(4절 소음 + 음성)와 같고, 창 확률이 같은 기기의 고속 판정 결과와 전 창 일치")
else:
    w("미측정 (13_a23_measure.py power start → 28_a23_power.py)")

dr, sr = J("direct_rec.json"), J("short_rule.json")
w(f"\n## 7. 직접 녹음 비명 (PC, 녹음 {dr['synthesis']['n_recordings']}개 × 단계 3 × 3회 = {dr['synthesis']['n']}개, 앞뒤 {dr['synthesis']['pad_sec']:.0f} s 배경 소음 합성)\n")
w("짧은 비명(1 s 안팎)을 의도해 녹음 — 연속 3창 규칙이 짧은 비명에서 얼마나 놓치는지 보는 보조 실험\n")
w("| 실험군 | 연속 1창 % | 연속 2창 % | 연속 3창(본 규칙) % | 단계 1 / 2 / 3 % (연속 3창) |")
w("|---|---|---|---|---|")
for v, x in dr["summary"].items():
    w(f"| {v} | {x['K1']['recall']:.1f} | {x['K2']['recall']:.1f} | {x['K3']['recall']:.1f} | "
      f"{x['K3']['stage1']:.1f} / {x['K3']['stage2']:.1f} / {x['K3']['stage3']:.1f} |")
p2 = sr["chosen"].get("P2")
if p2:
    w(f"\n보조 규칙 P2(PC · 2창 평균 확률 ≥ {p2['T']} 인 창이 연속 2개면 경보, 기존 규칙과 OR · {sr['selection']['by']}) 적용 시 짧은 비명 재현율 : "
      + " · ".join(f"{v} {sr['base'][v]['short']:.1f} → {p2[v]['short']:.1f} %" for v in ("B", "C2", "C4") if v in p2)
      + " / 시험셋 정상 오경보 : " + " · ".join(f"{v} {sr['base'][v]['test']['fp']} → {p2[v]['test']['fp']}" for v in ("B", "C2", "C4") if v in p2)
      + " / FA/h(소음만, PC 고속 판정) : " + " · ".join(f"{v} {sr['base'][v]['fah_noise']:.0f} → {p2[v]['fah_noise']:.0f}" for v in ("B", "C2", "C4") if v in p2))

fs = J("final_selection.json")
sel = fs["selection"]
w("\n## 8. 최종 모델 선정 (29_final_selection.py · 전체 표는 results/final_selection.md, 그래프는 results/figures/tradeoff.png)\n")
w(f"선정 규칙 : {sel['rule']}\n")
w(f"- 규칙 그대로의 후보 : {', '.join(sel['strict_candidates']) or '없음'} → {sel['strict_choice'] or '선정 없음'}")
if sel.get("relaxed_choice"):
    w(f"- {sel['relaxed_note']} : 후보 {', '.join(sel['relaxed_candidates'])} → **{sel['relaxed_choice']}**")
    gch, gb = fs["groups"][sel["relaxed_choice"]], fs["groups"]["B"]
    w(f"- {sel['relaxed_choice']} : 창당 지연 {gch['latency_ms']} ms ({gch['latency_vs_B_pct']:+.1f} %) · 크기 {gch['size_mb']} MB ({gch['size_vs_B_pct']:+.0f} %) · "
      f"재현율 {gch['recall']} % ({-gch['recall_drop_pp']:+.1f} %p) · FA/h {gch['fa_per_h_noise']:.0f} (B {gb['fa_per_h_noise']:.0f}) · "
      f"알림 지연 {gch['alarm_mean_ms']} ms (B {gb['alarm_mean_ms']} ms)"
      + (f" · 전력 {gch['power_mw']} mW, 추론 몫 {gch['infer_power_mw']} mW (B {gb['power_mw']} · {gb['infer_power_mw']} mW)"
         if gch.get("power_mw") and gb.get("power_mw") else ""))
(R / "SUMMARY.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
