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
w("| 실험군 | 시행 | 측정 | 평균 ms | p95 ms | 최대 ms | 800 ms 초과 | 판정 구간 평균 ms | 피크 RSS MB | 피크 PSS MB |")
w("|---|---|---|---|---|---|---|---|---|---|")
for v, a in a23["alarm"].items():
    w(f"| {v} | {a['trials']} | {a['measured']} | {a['mean_ms']:.1f} | {a['p95_ms']:.1f} | {a['max_ms']:.1f} | {a['over_800']} | "
      f"{a['decide_mean_ms']:.1f} | {a['peak_rss_mb']:.1f} | {a['peak_pss_mb']:.1f} |")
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
w("| 실험군 | head | 소음만 FA/h | 소음 + 음성 FA/h | 경보 난 음성 /250 |")
w("|---|---|---|---|---|")
for f, hn in ((fah1, "v1"), (fah2, "v2")):
    for v, x in f["results"].items():
        if "device_noise" in x:
            w(f"| {v} | {hn} | {x['device_noise']['fa_per_h']:.0f} | {x['device_mix']['fa_per_h']:.0f} | {x['device_mix']['voices_alarmed']} |")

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
(R / "SUMMARY.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
