# ============================================================
# export_to_bentoml.py —— Chapter 9.1.1 & 9.1.2 匯出部署腳本
# ============================================================
# 對應課本 Chapter 9：
#   9.1.1 從 MLflow Model Registry 下載 @champion 模型檔案到本地
#   9.1.2 使用 bentoml.mlflow.import_model() 匯入 BentoML Model Store
#         （同時保留底層 sklearn 模型供回傳 6 大曲風預測機率分布）
#
# 執行方式：
#   uv run python -m mlops.export_to_bentoml
# ------------------------------------------------------------

import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import bentoml
import mlflow
import mlflow.artifacts
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from backend.app.config import (
    FEATURE_COLS,
    MLFLOW_CHAMPION_ALIAS,
    MLFLOW_REGISTERED_MODEL_NAME,
    MLOPS_SUMMARY_PATH,
    get_mlflow_tracking_uri,
)

DOWNLOAD_DIR = PROJECT_ROOT / "mlops" / "downloaded_mlflow_model"


def export_champion_to_bentoml() -> dict:
    tracking_uri = get_mlflow_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    # 1. 取得 @champion 模型版本與實際 artifact 來源 URI
    mv = client.get_model_version_by_alias(MLFLOW_REGISTERED_MODEL_NAME, MLFLOW_CHAMPION_ALIAS)
    model_uri = f"models:/{MLFLOW_REGISTERED_MODEL_NAME}@{MLFLOW_CHAMPION_ALIAS}"
    print(f"[Export] 來源 MLflow 模型：{model_uri} (version={mv.version}, run_id={mv.run_id})")

    # 2. 對應課本 9.1.1：示範將 MLflow 模型實體檔案下載到本機資料夾
    if DOWNLOAD_DIR.exists():
        shutil.rmtree(DOWNLOAD_DIR)
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    local_model_dir = mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{mv.run_id}/genre_classifier",
        dst_path=str(DOWNLOAD_DIR),
    )
    print(f"[Export] 已下載 MLflow 模型至：{local_model_dir}")

    # 3. 讀取底層 sklearn Pipeline（取得曲風類別與 predict_proba 機率能力）
    sk_pipeline = mlflow.sklearn.load_model(local_model_dir)
    classes = [str(c) for c in sk_pipeline.classes_]

    # 4. 對應課本 9.1.2：使用 bentoml.mlflow.import_model 正式匯入 BentoML Model Store
    bento_mlflow_model = bentoml.mlflow.import_model(
        "music_genre_classifier",
        local_model_dir,
        signatures={
            "predict": {"batchable": True, "batch_dim": 0},
        },
        labels={
            "chapter": "chapter_9",
            "source_registry": MLFLOW_REGISTERED_MODEL_NAME,
            "mlflow_version": str(mv.version),
            "mlflow_run_id": str(mv.run_id),
            "alias": MLFLOW_CHAMPION_ALIAS,
        },
        custom_objects={
            "feature_cols": FEATURE_COLS,
            "classes": classes,
        },
    )
    print(f"[Export] 已匯入 BentoML (mlflow flavour)：{bento_mlflow_model.tag}")

    # 同步存入一份 sklearn flavour，方便 BentoML Service 呼叫 predict_proba 回傳信心度分布
    bento_sk_model = bentoml.sklearn.save_model(
        "music_genre_classifier_proba",
        sk_pipeline,
        labels={
            "chapter": "chapter_9",
            "paired_mlflow_tag": str(bento_mlflow_model.tag),
            "mlflow_version": str(mv.version),
        },
        metadata={
            "feature_cols": FEATURE_COLS,
            "classes": classes,
            "mlflow_run_id": str(mv.run_id),
        },
    )
    print(f"[Export] 已同步儲存機率模型 (sklearn flavour)：{bento_sk_model.tag}")

    export_info = {
        "mlflow_model_uri": model_uri,
        "mlflow_version": str(mv.version),
        "mlflow_run_id": str(mv.run_id),
        "bentoml_mlflow_tag": str(bento_mlflow_model.tag),
        "bentoml_proba_tag": str(bento_sk_model.tag),
        "local_download_dir": local_model_dir,
        "classes": classes,
    }

    # 回寫至摘要檔供前端展示
    if MLOPS_SUMMARY_PATH.exists():
        summary = json.loads(MLOPS_SUMMARY_PATH.read_text(encoding="utf-8"))
        summary["bentoml_export"] = export_info
        MLOPS_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return export_info


if __name__ == "__main__":
    info = export_champion_to_bentoml()
    print("\n[DONE] BentoML 匯出完成：")
    print(json.dumps(info, ensure_ascii=False, indent=2))
