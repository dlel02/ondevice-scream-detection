"""수업 프로젝트용 학습 · 개발 · 시험 분할 (원본 음원 겹침 0).

- 시험 비명 500 : 기존 시험_비명_500 그대로 (원본 153개, 학습과 겹침 0)
- 개발 비명 250 : 학습 원본 중 일부(남 55 · 여 10)를 개발 전용으로 떼어 새로 합성
- 학습 비명 500 : 개발로 뗀 원본을 쓰는 기존 학습 클립을 빼고, 남은 원본으로 다시 채움(남 450 · 여 50)
- 정상          : 학습 500 · 개발 250(기존) 그대로, 시험 250은 남은 정상 원본 250개로 새로 합성
합성 방식은 기존과 같음 : 배경소음 고정 + 음원 gain 조정, 앞뒤 배경 5 s, 16 kHz 모노 16비트.
"""
import csv, io, math, random, sys, wave
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
ROOT = DATA_ROOT
OUT = BASE / "data"
BG = list(csv.DictReader(open(ROOT / "배경소음_250" / "background_manifest.csv", encoding="utf-8-sig")))
SR, PAD = 16000, 5.0
SNR = {1: (20.0, 30.0), 2: (10.0, 20.0), 3: (-5.0, 10.0)}
DEV_MALE, DEV_FEMALE = 55, 10
rng = random.Random(20261101)


def rows(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def read_mono(p):
    sr, d = wavfile.read(audio(p))
    if d.ndim > 1:
        d = d.mean(axis=1)
    a = d.astype(np.float32) / float(np.iinfo(d.dtype).max) if np.issubdtype(d.dtype, np.integer) else d.astype(np.float32)
    a = np.nan_to_num(a, copy=False)
    if sr != SR:
        g = math.gcd(sr, SR)
        a = resample_poly(a, SR // g, sr // g).astype(np.float32)
    return a


def rms(a):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64))))) if a.size else 0.0


def fit_noise(noise, n):
    if noise.size >= n:
        s = rng.randint(0, noise.size - n)
        return noise[s:s + n].copy()
    return np.tile(noise, math.ceil(n / noise.size))[:n].copy()


def synth(src, bg, out_path):
    """src 음원을 bg 배경에 단계 SNR로 섞어 저장. (길이, 목표 SNR) 반환."""
    stage = int(bg["stage"])
    voice = read_mono(src)
    noise = read_mono(bg["clip_path"])
    pad = int(PAD * SR)
    n = voice.size + 2 * pad
    bed = fit_noise(noise, n)
    act = bed[pad:pad + voice.size]
    snr = rng.uniform(*SNR[stage])
    mixed = bed.copy()
    mixed[pad:pad + voice.size] += voice * (rms(act) * 10 ** (snr / 20) / rms(voice))
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed *= 0.99 / peak
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(out_path, SR, (np.clip(mixed, -1, 1) * 32767).astype(np.int16))
    return n / SR, snr


def bgs_for(stages):
    """단계 목록에 맞춰 배경 클립을 고른다(같은 단계 안에서 골고루)."""
    by = {s: [b for b in BG if int(b["stage"]) == s] for s in (1, 2, 3)}
    pools = {s: [] for s in (1, 2, 3)}
    out = []
    for s in stages:
        if not pools[s]:
            pools[s] = by[s][:]
            rng.shuffle(pools[s])
        out.append(pools[s].pop())
    return out


def name(p):
    return Path(p).name.strip().lower()


def main():
    lab = rows(ROOT / "yamnet_finetune_dataset" / "labels.csv")
    tr_s = [r for r in lab if r["split"] == "train" and r["target"] == "1"]
    tr_n = [r for r in lab if r["split"] == "train" and r["target"] == "0"]
    src_path = lambda g, fn: ROOT / "비명" / g / fn

    # ---- 개발 전용 원본 선정 ----
    origs = sorted({(r["gender"], r["source"].strip()) for r in tr_s})
    male = [o for o in origs if o[0] == "남자"]
    female = [o for o in origs if o[0] == "여자"]
    rng.shuffle(male); rng.shuffle(female)
    dev_o = male[:DEV_MALE] + female[:DEV_FEMALE]
    dev_keys = {(g, name(f)) for g, f in dev_o}
    keep_m = [o for o in male[DEV_MALE:]]
    keep_f = [o for o in female[DEV_FEMALE:]]
    print(f"학습 비명 원본 {len(origs)} (남 {len(male)} · 여 {len(female)}) → 개발 전용 {len(dev_o)}, 학습 유지 {len(keep_m) + len(keep_f)}")

    split = []  # path, split, target, stage, gender, source, ev_start, ev_end, duration

    # ---- 학습 비명 : 유지 + 보충 ----
    kept = [r for r in tr_s if (r["gender"], name(r["source"])) not in dev_keys]
    for r in kept:
        d = float(r["duration_sec"])
        split.append([rel(ROOT / "yamnet_finetune_dataset" / r["filepath"]), "train", 1, r["stage"], r["gender"],
                      r["source"], PAD, round(d - PAD, 6), d])
    need = {"남자": 450 - sum(r["gender"] == "남자" for r in kept), "여자": 50 - sum(r["gender"] == "여자" for r in kept)}
    st_cnt = {s: sum(int(r["stage"]) == s for r in kept) for s in (1, 2, 3)}
    target_st = {1: 167, 2: 167, 3: 166}
    n_fill = need["남자"] + need["여자"]
    fill_stages = [s for s in (1, 2, 3) for _ in range(max(0, target_st[s] - st_cnt[s]))]
    fill_stages = (fill_stages + [1, 2, 3] * n_fill)[:n_fill]
    rng.shuffle(fill_stages)
    fills = []
    for g, pool in (("남자", keep_m), ("여자", keep_f)):
        for i in range(need[g]):
            fills.append((g, pool[i % len(pool)][1]))
    assert len(fills) == len(fill_stages), (len(fills), len(fill_stages))
    for k, ((g, fn), bg) in enumerate(zip(fills, bgs_for(fill_stages)), 1):
        out = OUT / "학습_비명_보충" / f"train_fill_s{bg['stage']}_{k:03d}.wav"
        d, snr = synth(src_path(g, fn), bg, out)
        split.append([rel(out), "train", 1, bg["stage"], g, fn, PAD, round(d - PAD, 6), round(d, 6)])
    print(f"학습 비명 : 유지 {len(kept)} + 보충 {len(fills)} = {len(kept) + len(fills)}")

    for r in tr_n:
        d = float(r["duration_sec"])
        split.append([rel(ROOT / "yamnet_finetune_dataset" / r["filepath"]), "train", 0, r["stage"], "",
                      r["source"], PAD, round(d - PAD, 6), d])

    # ---- 개발 비명 250 (개발 전용 원본만) ----
    dev_picks = [o for o in dev_o for _ in range(250 // len(dev_o))]
    dev_picks += rng.sample(dev_o, 250 - len(dev_picks))
    rng.shuffle(dev_picks)
    dev_stages = [1] * 83 + [2] * 83 + [3] * 84
    rng.shuffle(dev_stages)
    for k, ((g, fn), bg) in enumerate(zip(dev_picks, bgs_for(dev_stages)), 1):
        out = OUT / "개발_비명_250" / f"dev_scream_s{bg['stage']}_{k:03d}.wav"
        d, snr = synth(src_path(g, fn), bg, out)
        split.append([rel(out), "dev", 1, bg["stage"], g, fn, PAD, round(d - PAD, 6), round(d, 6)])

    # ---- 개발 정상 250 (기존) ----
    for r in rows(ROOT / "합성_단계별_정상_250" / "metadata.csv"):
        p = next((ROOT / "합성_단계별_정상_250").rglob(r["output_file"]))
        d = float(r["duration_sec"])
        split.append([rel(p), "dev", 0, r["stage"], "", name(r["voice_source"]), PAD, round(d - PAD, 6), d])

    # ---- 시험 비명 500 (기존) ----
    for r in rows(ROOT / "시험_비명_500" / "recall_labels.csv"):
        split.append([rel(r["audio_path"]), "test", 1, r["stage"], r["gender"], Path(r["scream_source"]).name,
                      float(r["event_start_sec"]), float(r["event_end_sec"]), float(r["duration_sec"])])

    # ---- 시험 정상 250 (남은 정상 원본) ----
    used_n = {name(r["source"]) for r in tr_n} | {name(r["voice_source"]) for r in rows(ROOT / "합성_단계별_정상_250" / "metadata.csv")}
    voices = [r for r in rows(ROOT / "정상음성" / "manifest.csv") if name(r["audio_file"]) not in used_n]
    print(f"시험 정상용 남은 원본 {len(voices)}개")
    stages = [1] * 83 + [2] * 83 + [3] * 84
    rng.shuffle(stages)
    meta = []
    for k, (v, bg) in enumerate(zip(voices, bgs_for(stages)), 1):
        out = OUT / "시험_정상_250" / f"test_normal_s{bg['stage']}_{k:03d}.wav"
        d, snr = synth(v["audio_path"], bg, out)
        split.append([rel(out), "test", 0, bg["stage"], "", v["audio_file"], PAD, round(d - PAD, 6), round(d, 6)])
        meta.append({"output_file": out.name, "stage": bg["stage"], "voice_source": rel(v["audio_path"]),
                     "noise_clip": bg["clip_file"], "target_snr_db": round(snr, 3), "duration_sec": round(d, 6)})
    with open(OUT / "시험_정상_250" / "metadata.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0])); w.writeheader(); w.writerows(meta)

    with open(OUT / "split.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "target", "stage", "gender", "source", "event_start", "event_end", "duration"])
        w.writerows(split)

    # ---- 요약 · 겹침 검사 ----
    def origin(r):
        return (r[4] if r[2] == 1 else "정상", name(r[5]))
    for sp in ("train", "dev", "test"):
        rs = [r for r in split if r[1] == sp]
        sc = [r for r in rs if r[2] == 1]
        print(f"{sp}: 비명 {len(sc)} (남 {sum(r[4] == '남자' for r in sc)} · 여 {sum(r[4] == '여자' for r in sc)}, "
              f"단계 {[sum(str(r[3]) == str(s) for r in sc) for s in (1, 2, 3)]}) · 정상 {len(rs) - len(sc)}")
    sets = {sp: {(r[2],) + origin(r) for r in split if r[1] == sp} for sp in ("train", "dev", "test")}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        inter = sets[a] & sets[b]
        print(f"원본 겹침 {a}∩{b} : 비명 {sum(k[0] == 1 for k in inter)} · 정상 {sum(k[0] == 0 for k in inter)}")


if __name__ == "__main__":
    main()
