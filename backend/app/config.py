# ============================================================
# config.py —— 全系統設定中心（統一管理所有連線位址與環境變數）
# ============================================================
# 生活比喻：
#   這個檔案就像「總機通訊錄」，裡面記錄了倉庫（PostgreSQL）、
#   向量檔案櫃（Qdrant）、實驗室（MLflow）、模型便當盒（BentoML）
#   各自的電話號碼（URL）與通行證（API Key）。
#   這樣不管是本機 demo 還是 Render 雲端部署，都不必改動業務程式碼。
# ------------------------------------------------------------

import os
from pathlib import Path
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent        # backend/app/
BACKEND_DIR = APP_DIR.parent                     # backend/
PROJECT_ROOT = BACKEND_DIR.parent                # music-mlops-final/

# 若根目錄有 .env 檔就自動載入（雲端平台則直接注入系統環境變數）
load_dotenv(PROJECT_ROOT / ".env")


def normalize_database_url(raw_url: str) -> str:
    """
    將 Render 提供的 postgres:// 或 postgresql:// 網址，
    自動轉換為 SQLAlchemy + psycopg3 認得的 postgresql+psycopg:// 格式。
    （避坑：若不轉換，SQLAlchemy 預設會去找 psycopg2 而啟動失敗。）
    """
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def get_database_url() -> str:
    raw = os.environ.get("DATABASE_URL", "").strip()
    if raw:
        return normalize_database_url(raw)
    return f"sqlite:///{(BACKEND_DIR / 'music.db').as_posix()}"


def get_database_mode() -> str:
    raw = os.environ.get("DATABASE_URL", "").strip()
    if not raw:
        return "local_sqlite"
    if "render.com" in raw:
        return "render_postgresql"
    if raw.startswith("postgres"):
        return "postgresql"
    return "custom"


def get_qdrant_url() -> str:
    return os.environ.get("QDRANT_URL", "").strip()


def get_qdrant_api_key() -> str | None:
    key = os.environ.get("QDRANT_API_KEY", "").strip()
    return key or None


def get_qdrant_mode() -> str:
    url = get_qdrant_url()
    if not url:
        return "local_storage"
    if "cloud.qdrant.io" in url:
        return "qdrant_cloud"
    return "qdrant_server"


def get_qdrant_local_path() -> Path:
    path = PROJECT_ROOT / "qdrant_storage"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_mlflow_tracking_uri() -> str:
    """
    回傳 MLflow Tracking Server 位址。
    預設使用本機 SQLite 後端資料庫（而非純 file:./mlruns），
    如此才能在免 Docker 的 Windows 本機完整使用 Model Registry（版本與 @champion 別名）。
    """
    raw = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if raw:
        return raw
    mlflow_dir = PROJECT_ROOT / "mlflow_data"
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    db_path = (mlflow_dir / "mlflow.db").as_posix()
    return f"sqlite:///{db_path}"


def get_mlflow_artifact_root() -> str:
    art_dir = PROJECT_ROOT / "mlflow_data" / "mlartifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    return art_dir.as_uri()


QDRANT_COLLECTION_SONGS = os.environ.get("QDRANT_COLLECTION_SONGS", "song_features")
QDRANT_COLLECTION_USERS = os.environ.get("QDRANT_COLLECTION_USERS", "user_song_vectors")

MLFLOW_EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "music-genre-classification")
MLFLOW_REGISTERED_MODEL_NAME = os.environ.get("MLFLOW_REGISTERED_MODEL_NAME", "MusicGenreClassifier")
MLFLOW_CHAMPION_ALIAS = os.environ.get("MLFLOW_CHAMPION_ALIAS", "champion")

BENTOML_URL = os.environ.get("BENTOML_URL", "http://127.0.0.1:3000").rstrip("/")
MLOPS_SUMMARY_PATH = PROJECT_ROOT / "mlops" / "latest_training_summary.json"
MLOPS_CONFUSION_MATRIX_PATH = PROJECT_ROOT / "mlops" / "confusion_matrix_champion.png"

# Chapter 8 音樂曲風分類模型使用的 8 項標準音訊特徵
FEATURE_COLS = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "acousticness",
    "speechiness",
    "instrumentalness",
    "loudness",
]
