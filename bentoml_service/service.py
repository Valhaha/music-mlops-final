# ============================================================
# service.py —— Chapter 9.1.3 BentoML 音樂曲風分類 API 服務
# ============================================================
# 生活比喻：
#   MLflow 像是「研發廚房」，裡面的模型雖然做好了，但不能直接讓客人衝進廚房點菜；
#   BentoML 則是「保溫便當盒＋得來速窗口」，把最佳模型 (@champion) 穩穩打包，
#   開在 http://127.0.0.1:3000 對外提供高速、有型別檢查的 REST API。
#
# 啟動方式：
#   uv run bentoml serve bentoml_service.service:MusicGenreClassifierService --port 3000
# ------------------------------------------------------------

import time
from typing import Dict, List

import bentoml
import pandas as pd
from pydantic import BaseModel, Field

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


class AudioFeaturesInput(BaseModel):
    danceability: float = Field(..., ge=0.0, le=1.0, description="舞曲感 (0~1)")
    energy: float = Field(..., ge=0.0, le=1.0, description="能量感 (0~1)")
    valence: float = Field(..., ge=0.0, le=1.0, description="正向情緒 (0~1)")
    tempo: float = Field(..., ge=40.0, le=220.0, description="節奏 BPM (40~220)")
    acousticness: float = Field(..., ge=0.0, le=1.0, description="原聲/不插電感 (0~1)")
    speechiness: float = Field(..., ge=0.0, le=1.0, description="人聲說唱比例 (0~1)")
    instrumentalness: float = Field(..., ge=0.0, le=1.0, description="純樂器比例 (0~1)")
    loudness: float = Field(..., ge=-40.0, le=5.0, description="響度 dB (-40~5)")


class GenrePredictionOutput(BaseModel):
    predicted_genre: str
    confidence: float
    probabilities: Dict[str, float]
    model_tag: str
    latency_ms: float


@bentoml.service(
    name="music_genre_classifier_service",
    traffic={"timeout": 60},
    http={"port": 3000},
)
class MusicGenreClassifierService:
    """將 Chapter 8 的 MLflow @champion 模型封裝為 BentoML 即時推論 API。"""

    def __init__(self) -> None:
        # 載入由 export_to_bentoml.py 匯入的 MLflow 模型與機率模型
        self.mlflow_ref = bentoml.models.get("music_genre_classifier:latest")
        self.mlflow_model = bentoml.mlflow.load_model(self.mlflow_ref)

        self.proba_ref = bentoml.models.get("music_genre_classifier_proba:latest")
        self.proba_model = bentoml.sklearn.load_model(self.proba_ref)

        self.classes = [str(c) for c in self.proba_model.classes_]
        self.model_tag = str(self.mlflow_ref.tag)

    @bentoml.api
    def predict(self, features: AudioFeaturesInput) -> GenrePredictionOutput:
        """單首歌曲曲風分類：嚴格透過 MLflow Signature DataFrame 進行推論。"""
        t0 = time.perf_counter()
        df_in = pd.DataFrame([features.model_dump()], columns=FEATURE_COLS)

        # 主預測走 MLflow 模型（驗證 Signature Schema）
        pred_genre = str(self.mlflow_model.predict(df_in)[0])

        # 信心機率分布由配對的 sklearn Pipeline 計算
        probs = self.proba_model.predict_proba(df_in)[0]
        prob_map = {
            c: round(float(p), 4)
            for c, p in sorted(zip(self.classes, probs), key=lambda kv: kv[1], reverse=True)
        }
        confidence = round(float(max(probs)), 4)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return GenrePredictionOutput(
            predicted_genre=pred_genre,
            confidence=confidence,
            probabilities=prob_map,
            model_tag=self.model_tag,
            latency_ms=latency_ms,
        )

    @bentoml.api
    def predict_batch(self, items: List[AudioFeaturesInput]) -> List[GenrePredictionOutput]:
        """批次歌曲曲風分類。"""
        return [self.predict(item) for item in items]

    @bentoml.api
    def model_info(self) -> dict:
        """回傳目前 BentoML 服務載入的模型標籤與來源 MLflow 資訊。"""
        return {
            "service_name": "music_genre_classifier_service",
            "mlflow_bento_tag": self.model_tag,
            "proba_bento_tag": str(self.proba_ref.tag),
            "labels": dict(self.mlflow_ref.info.labels),
            "feature_cols": FEATURE_COLS,
            "classes": self.classes,
        }
