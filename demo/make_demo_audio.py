"""동작 데모용 재생 음원 → demo/demo_audio.wav (16 kHz · 16비트 · 모노) + demo/segments.json
시험셋에서 같은 공장 소음 환경의 정상(작업장 대화)과 비명을 짝지어 앞뒤를 자르고 무음과 이어 붙인다(약 52초).
고른 기준 : A23 기기 정확도 측정(eval_C4)에서 비명은 연속 경보가 길게 난 것, 정상은 최대 확률이 낮은 것.
사용 : python demo/make_demo_audio.py"""
import json, pathlib, sys
import numpy as np, soundfile as sf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from config import BASE, DATA_ROOT  # 경로 설정은 config.py
ROOT = DATA_ROOT
D = pathlib.Path(__file__).parent
SR = 16000
N, S = BASE / "data" / "시험_정상_250", ROOT / "시험_비명_500" / "2단계"
PLAN = [  # (종류, 화면 표시, 파일, 자를 구간 s) — 무음은 파일 None
    ("silence", "재생 없음 (주변 소리)", None, 4.0),
    ("normal", "정상 — 작업장 대화 + 식품공장 소음", N / "test_normal_s2_116.wav", (3.0, 11.0)),
    ("silence", "재생 없음", None, 2.0),
    ("scream", "비명 — 식품공장 소음 위 (SNR 12 dB)", S / "식품공장" / "test_scream_s2_451_snr_+12.03dB.wav", (3.0, 14.0)),
    ("silence", "재생 없음", None, 3.0),
    ("normal", "정상 — 작업장 대화 + 물류창고 소음", N / "test_normal_s2_185.wav", (3.0, 11.0)),
    ("silence", "재생 없음", None, 2.0),
    ("scream", "비명 — 물류창고 소음 위 (SNR 19 dB)", S / "물류창고" / "test_scream_s2_342_snr_+18.90dB.wav", (3.0, 13.5)),
    ("silence", "재생 없음 (주변 소리)", None, 4.0),
]
FADE = int(0.05 * SR)

out, segs, t = [], [], 0.0
for kind, label, f, span in PLAN:
    if f is None:
        x = np.zeros(int(span * SR), dtype=np.float32)
    else:
        y, sr = sf.read(f, dtype="float32"); assert sr == SR
        x = y[int(span[0] * SR):int(span[1] * SR)].copy()
        x[:FADE] *= np.linspace(0, 1, FADE); x[-FADE:] *= np.linspace(1, 0, FADE)
    d = len(x) / SR
    seg = dict(kind=kind, label=label, start_s=round(t, 3), end_s=round(t + d, 3))
    if f is not None:
        seg.update(file=f.name, clip_span_s=list(span))
        if kind == "scream":                                   # 시험셋 원본에서 비명 구간은 5.0 s부터
            seg["scream_from_s"] = round(t + 5.0 - span[0], 3)
    segs.append(seg); out.append(x); t += d
a = np.concatenate(out)
sf.write(D / "demo_audio.wav", (np.clip(a, -1, 1) * 32767).astype(np.int16), SR, subtype="PCM_16")
(D / "segments.json").write_text(json.dumps(dict(sr=SR, duration_s=round(t, 3), segments=segs), ensure_ascii=False, indent=1), encoding="utf-8")
print(f"demo_audio.wav {t:.1f} s · 구간 {len(segs)}개")
