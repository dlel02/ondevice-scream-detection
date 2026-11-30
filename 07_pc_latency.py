"""PC 창당 추론 지연 · 피크 메모리 (평가 프로토콜 1 · 2-2).
창 1개(15,600 샘플) 입력 → 비명 확률 출력까지(전처리 log-mel 포함), 배치 1, CPU 4 스레드.
워밍업 10회 후 100회 × 5세트. 입력은 시험셋 실제 음원의 창.
사용: python 07_pc_latency.py <a0_tf|a_tf|tfl_fp32|tfl_fp16|tfl_dint8|tfl_c3s|tfl_c3w|tfl_c3l|tfl_c3lw|tfl_c3m1|tfl_c3m2|tfl_c3m3|tfl_c3a16>"""
import ctypes, csv, io, json, sys, time, pathlib
from ctypes import wintypes
import numpy as np
from scipy.io import wavfile

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import BASE, DATA_ROOT, APP, ADB, NOISE_DIR, audio, rel  # 경로 설정은 config.py 한 곳에서
W, HOP, THREADS = 15600, 7800, 4
kind = sys.argv[1]


class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


K32 = ctypes.WinDLL("kernel32"); PSAPI = ctypes.WinDLL("psapi")
K32.GetCurrentProcess.restype = wintypes.HANDLE
PSAPI.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
# 측정 조건 고정 : 서로 다른 물리 P코어 4개(논리 0 · 2 · 4 · 6)에 고정, 높은 우선순위
K32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
K32.SetProcessAffinityMask(K32.GetCurrentProcess(), 0b1010101)
K32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
K32.SetPriorityClass(K32.GetCurrentProcess(), 0x80)  # HIGH_PRIORITY_CLASS


def peak_mb():
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    PSAPI.GetProcessMemoryInfo(K32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.PeakWorkingSetSize / 2 ** 20


# 입력 창 : 시험셋 비명 · 정상 클립에서 510개
rows = [r for r in csv.DictReader(open(BASE / "data" / "split.csv", encoding="utf-8-sig")) if r["split"] == "test"]
wins = []
for r in rows[::25]:
    y = wavfile.read(audio(r["path"]))[1].astype(np.float32) / 32768.0
    wins += [y[s:s + W] for s in range(0, len(y) - W + 1, HOP)]
wins = wins[:510]

base_mb = peak_mb()
import tensorflow as tf
hw = np.load(BASE / "models" / "head_fp32_weights.npz")
Wt = [hw[f"arr_{i}"] for i in range(6)]

if kind in ("a0_tf", "a_tf"):
    tf.config.threading.set_intra_op_parallelism_threads(THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    import tensorflow_hub as hub
    yam = hub.load("https://tfhub.dev/google/yamnet/1")

    def yam_scores(x):
        return yam(x)[0].numpy()[0]
else:
    def _interp(name):
        i = tf.lite.Interpreter(model_content=(BASE / "models" / f"{name}.tflite").read_bytes(), num_threads=THREADS)
        i.allocate_tensors()
        return i, i.get_input_details()[0]["index"], i.get_output_details()[0]["index"]

    def _run(m, x):
        m[0].set_tensor(m[1], x); m[0].invoke(); return m[0].get_tensor(m[2])

    if kind in ("tfl_c3s", "tfl_c3l", "tfl_c3m1", "tfl_c3m2", "tfl_c3m3", "tfl_c3a16"):   # 전처리 FP32 + 합성곱 본체 INT8(혼합 포함)
        _fe = _interp("c3_frontend_fp32")
        _bb = _interp({"tfl_c3s": "c3_backbone_int8", "tfl_c3l": "c3_backbone_logit_int8",
                       "tfl_c3m1": "c3_backbone_logit_m1", "tfl_c3m2": "c3_backbone_logit_m2",
                       "tfl_c3m3": "c3_backbone_logit_m3", "tfl_c3a16": "c3_backbone_logit_a16"}[kind])
        _post = (lambda v: v) if kind == "tfl_c3s" else (lambda v: 1 / (1 + np.exp(-v)))

        def yam_scores(x):
            return _post(_run(_bb, _run(_fe, x))[0])
    else:
        _m = _interp({"tfl_c3w": "c3_whole_int8", "tfl_c3lw": "c3_whole_logit_int8"}.get(kind, f"yamnet_{kind[4:]}"))
        _post = (lambda v: 1 / (1 + np.exp(-v))) if kind == "tfl_c3lw" else (lambda v: v)

        def yam_scores(x):
            return _post(_run(_m, x)[0])

prev = np.zeros(521, np.float32)


def step(x):
    """창 1개 → 비명 확률 (A0은 YAMNet 'Screaming' 점수만)."""
    global prev
    s = yam_scores(x)
    if kind == "a0_tf":
        return float(s[11])
    p = (s + prev) / 2; prev = s
    h = np.maximum(p @ Wt[0] + Wt[1], 0); h = np.maximum(h @ Wt[2] + Wt[3], 0)
    return float(1 / (1 + np.exp(-(h @ Wt[4] + Wt[5])))[0])


for x in wins[:10]:
    step(x)
sets = []
for k in range(5):
    ts = []
    for x in wins[10 + k * 100: 10 + (k + 1) * 100]:
        t = time.perf_counter(); step(x); ts.append((time.perf_counter() - t) * 1000)
    sets.append(ts)
allt = np.concatenate(sets)
out = dict(kind=kind, mean_ms=float(allt.mean()), p95_ms=float(np.percentile(allt, 95)), max_ms=float(allt.max()),
           set_means=[float(np.mean(s)) for s in sets], peak_mb=peak_mb(), python_base_mb=base_mb, n=len(allt))
print(json.dumps(out, ensure_ascii=False))
with open(BASE / "results" / "pc_latency.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(out, ensure_ascii=False) + "\n")
