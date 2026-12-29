# ============================================================
# mlflow_tracking.py —— 後端與 MLflow 的橋樑（安全唯讀摘要與選用追蹤）
# ============================================================
import json
import os
from typing import Any

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

from .config import (
    MLFLOW_CHAMPION_ALIAS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_REGISTERED_MODEL_NAME,
    MLOPS_CONFUSION_MATRIX_PATH,
    MLOPS_SUMMARY_PATH,
    get_mlflow_tracking_uri,
)


def log_recommendation(method: str, seed_id: str, limit: int, n_results: int) -> None:
    """將推薦請求選用記錄至 MLflow；失敗時靜默略過，絕不影響主流程。"""
    try:
        import mlflow
        mlflow.set_tracking_uri(get_mlflow_tracking_uri())
        mlflow.set_experiment("music-recommender-api")
        with mlflow.start_run(run_name=f"rec_{method}"):
            mlflow.log_param("method", method)
            mlflow.log_param("seed", seed_id)
            mlflow.log_param("limit", limit)
            mlflow.log_metric("num_results", n_results)
    except Exception:
        pass


def load_mlflow_summary() -> dict[str, Any]:
    """讀取 Chapter 8 訓練產出的實驗摘要；若尚無檔案則回傳引導訊息。"""
    if not MLOPS_SUMMARY_PATH.exists():
        return {
            "ready": False,
            "message": "尚未執行 Chapter 8 模型訓練腳本（請執行：uv run python -m mlops.train_genre_classifier）",
            "tracking_uri": get_mlflow_tracking_uri(),
            "experiment_name": MLFLOW_EXPERIMENT_NAME,
            "registered_model_name": MLFLOW_REGISTERED_MODEL_NAME,
        }
    data = json.loads(MLOPS_SUMMARY_PATH.read_text(encoding="utf-8"))
    data["ready"] = True
    data["has_confusion_matrix"] = MLOPS_CONFUSION_MATRIX_PATH.exists()
    return data


def run_signature_verification() -> dict[str, Any]:
    """即時呼叫 Chapter 8.3 Signature 驗證，回傳合規輸入成功 & 錯誤輸入被攔截的實測證據。"""
    try:
        import mlflow
        import pandas as pd
        from .config import FEATURE_COLS

        tracking_uri = get_mlflow_tracking_uri()
        mlflow.set_tracking_uri(tracking_uri)
        model_uri = f"models:/{MLFLOW_REGISTERED_MODEL_NAME}@{MLFLOW_CHAMPION_ALIAS}"
        loaded_model = mlflow.pyfunc.load_model(model_uri)

        valid_df = pd.DataFrame([{
            "danceability": 0.82,
            "energy": 0.90,
            "valence": 0.58,
            "tempo": 128.0,
            "acousticness": 0.06,
            "speechiness": 0.07,
            "instrumentalness": 0.48,
            "loudness": -4.8,
        }], columns=FEATURE_COLS)
        valid_pred = loaded_model.predict(valid_df)

        # 刻意送入缺少欄位且名稱錯誤的資料，測試 MLflow Signature 守門員
        invalid_df = pd.DataFrame({"wrong_column": [123.0], "another_bad_col": [0.5]})
        invalid_blocked = False
        invalid_error = ""
        try:
            loaded_model.predict(invalid_df)
        except Exception as exc:
            invalid_blocked = True
            invalid_error = str(exc)

        sig = loaded_model.metadata.signature
        return {
            "ok": True,
            "model_uri": model_uri,
            "signature_inputs": str(sig.inputs) if sig else None,
            "signature_outputs": str(sig.outputs) if sig else None,
            "valid_test": {
                "passed": True,
                "sample_input": valid_df.to_dict(orient="records")[0],
                "prediction": str(valid_pred[0]),
            },
            "invalid_test": {
                "blocked_by_signature": invalid_blocked,
                "sample_input": invalid_df.to_dict(orient="records")[0],
                "error_message": invalid_error,
            },
        }
    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
        }
