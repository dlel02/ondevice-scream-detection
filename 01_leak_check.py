"""학습 · 개발 · 시험 세트의 원본 음원 겹침 검사 (원본 ID = 원본 파일 경로 기준)."""
import csv, io, sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
ROOT = DATA_ROOT


def rows(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def key(gender, name):
    return f"{gender}/{Path(name).name.strip().lower()}"


def gender_of(path):
    return "여자" if "\\여자\\" in path or "/여자/" in path else "남자"


lab = rows(ROOT / "yamnet_finetune_dataset" / "labels.csv")
train_s = {key(r["gender"], r["source"]) for r in lab if r["split"] == "train" and r["target"] == "1"}
train_n = {Path(r["source"]).name.lower() for r in lab if r["split"] == "train" and r["target"] == "0"}

dev_s = {key(gender_of(r["scream_source"]), r["scream_source"]) for r in rows(ROOT / "합성_단계별_비명_250" / "metadata.csv")}
dev_n = {Path(r["voice_source"]).name.lower() for r in rows(ROOT / "합성_단계별_정상_250" / "metadata.csv")}
test_s = {key(r["gender"], r["scream_source"]) for r in rows(ROOT / "시험_비명_500" / "metadata.csv")}
tn_meta = BASE / "data" / "시험_정상_250" / "metadata.csv"
test_n = {Path(r["voice_source"]).name.lower() for r in rows(tn_meta)} if tn_meta.exists() else set()

print("[비명 원본 수] 학습 %d · 개발 %d · 시험 %d" % (len(train_s), len(dev_s), len(test_s)))
print("  학습∩개발 %d · 학습∩시험 %d · 개발∩시험 %d" % (len(train_s & dev_s), len(train_s & test_s), len(dev_s & test_s)))
print("[정상 원본 수] 학습 %d · 개발 %d · 시험 %d" % (len(train_n), len(dev_n), len(test_n)))
print("  학습∩개발 %d · 학습∩시험 %d · 개발∩시험 %d" % (len(train_n & dev_n), len(train_n & test_n), len(dev_n & test_n)))
