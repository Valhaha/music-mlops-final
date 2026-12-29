# ============================================================
# verify_signature.py —— Chapter 8.3 Model Signature 驗證腳本
# ============================================================
# 生活比喻：
#   Model Signature 就像是餐廳廚房的「點單檢查口」。
#   正確格式（8 個欄位都在且型別正確）→ 放行出餐並回傳曲風；
#   格式錯誤（少填欄位或亂填欄位名）→ 當場退單並印出清楚的錯誤原因！
#
# 執行方式：
#   uv run python -m mlops.verify_signature
# ------------------------------------------------------------

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import mlflow
import mlflow.artifacts
import mlflow.pyfunc
import pandas as pd

from backend.app.config import (
    FEATURE_COLS,
    MLFLOW_CHAMPION_ALIAS,
    MLFLOW_REGISTERED_MODEL_NAME,
    get_mlflow_tracking_uri,
)


def main() -> None:
    tracking_uri = get_mlflow_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    model_uri = f"models:/{MLFLOW_REGISTERED_MODEL_NAME}@{MLFLOW_CHAMPION_ALIAS}"

    print(f"[Signature] 載入模型：{model_uri}")
    loaded_model = mlflow.pyfunc.load_model(model_uri)

    print("\n--- 1. Model Signature ---")
    print(loaded_model.metadata.signature)

    print("\n--- 2. Saved Input Example ---")
    example_info = loaded_model.metadata.saved_input_example_info
    if example_info:
        example_rel = example_info["artifact_path"]
        print(f"Artifact 路徑：{example_rel}")
        local_path = mlflow.artifacts.download_artifacts(artifact_uri=f"{model_uri}/{example_rel}")
        content = Path(local_path).read_text(encoding="utf-8")
        try:
            print(json.dumps(json.loads(content), ensure_ascii=False, indent=2)[:800])
        except Exception:
            print(content[:800])

    print("\n--- 3. 正確格式推論測試 ---")
    valid_input = pd.DataFrame([
        {
            "danceability": 0.84,
            "energy": 0.91,
            "valence": 0.57,
            "tempo": 130.0,
            "acousticness": 0.05,
            "speechiness": 0.08,
            "instrumentalness": 0.50,
            "loudness": -4.6,
        },
        {
            "danceability": 0.42,
            "energy": 0.34,
            "valence": 0.58,
            "tempo": 84.0,
            "acousticness": 0.82,
            "speechiness": 0.05,
            "instrumentalness": 0.55,
            "loudness": -14.5,
        },
    ], columns=FEATURE_COLS)
    preds = loaded_model.predict(valid_input)
    print(f"預測結果（預期：電子音樂、爵士）：{list(preds)}")

    print("\n--- 4. 錯誤格式攔截測試（驗證 Signature 是否生效）---")
    wrong_input = pd.DataFrame({"wrong_col": [1.0, 2.0]})
    try:
        loaded_model.predict(wrong_input)
        print("[WARN] 預期應該攔截錯誤，但模型沒有拋出例外！")
        sys.exit(1)
    except Exception as exc:
        print(f"[PASS] Signature 成功攔截非法輸入！例外訊息：\n  {exc}")


if __name__ == "__main__":
    main()
