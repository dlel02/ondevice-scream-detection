"""경로 설정 — 모든 스크립트(01~29 · demo/)가 경로를 이 파일에서 읽는다. 다른 PC에서는 환경 변수로 바꾼다.
BASE (= ROOT) : 이 저장소 폴더 (코드 · models/ · results/ · data/ 데이터 목록)
DATA_ROOT     : 음원 데이터 최상위 폴더. 환경 변수 ONDEVICE_DATA_ROOT, 기본값 = 저장소의 상위 폴더
APP           : 측정 앱 프로젝트 폴더. ONDEVICE_APP_DIR, 기본값 android_app/ (12_prep_device.py가 devdata/를 만든다)
ADB           : adb 실행 파일. 환경 변수 ADB, 없으면 PATH의 adb
데이터 목록(data/split.csv 등)의 경로는 DATA_ROOT 기준 상대 경로(POSIX)다. '온디바이스수업/'으로 시작하는 경로는 이 저장소 안을 뜻한다.
다른 PC에서 만든 절대 경로가 남아 있는 외부 메타데이터도 audio()가 알려진 데이터 폴더 이름을 찾아 DATA_ROOT 기준으로 바꿔 읽는다."""
import os, pathlib, shutil

ROOT = pathlib.Path(__file__).resolve().parent
BASE = ROOT
DATA_ROOT = pathlib.Path(os.environ.get("ONDEVICE_DATA_ROOT", ROOT.parent)).resolve()
APP = pathlib.Path(os.environ.get("ONDEVICE_APP_DIR", ROOT / "android_app")).resolve()
ADB = os.environ.get("ADB") or shutil.which("adb") or "adb"
NOISE_DIR = DATA_ROOT / "136-2.극한_소음_환경_소리_데이터" / "01-1.정식개방데이터" / "Training" / "01.원천데이터" / "TS_03.공장_04.기타소리.zip"

REPO_KEY = "온디바이스수업"          # 데이터 목록에서 이 저장소를 가리키는 첫 경로 이름
DATA_DIRS = ("yamnet_finetune_dataset", "합성_단계별_정상_250", "합성_단계별_비명_250", "시험_비명_500", "비명", "정상음성",
             "배경소음_250", "136-2.극한_소음_환경_소리_데이터")


def rel(p) -> str:
    """파일 경로 → 데이터 목록에 적는 상대 경로(POSIX). 저장소 안이면 '온디바이스수업/…', 아니면 DATA_ROOT 기준."""
    s = str(p)
    q = pathlib.Path(s)
    if q.is_absolute():
        for base, head in ((ROOT, (REPO_KEY,)), (DATA_ROOT, ())):
            try:
                return "/".join(head + q.resolve().relative_to(base).parts)
            except ValueError:
                pass
    parts = pathlib.PureWindowsPath(s).parts if "\\" in s or ":" in s[:3] else pathlib.PurePosixPath(s).parts
    for i, x in enumerate(parts):
        if x == REPO_KEY or x in DATA_DIRS:
            return "/".join(parts[i:])
    if not q.is_absolute():
        return "/".join(parts)
    raise ValueError(f"데이터 폴더 밖의 경로 : {s}")


def audio(p) -> pathlib.Path:
    """데이터 목록의 경로(상대 경로 · 다른 PC의 절대 경로 모두) → 이 PC의 실제 파일 경로."""
    q = pathlib.Path(str(p))
    if q.is_absolute() and q.exists():
        return q
    parts = rel(p).split("/")
    return ROOT.joinpath(*parts[1:]) if parts[0] == REPO_KEY else DATA_ROOT.joinpath(*parts)
