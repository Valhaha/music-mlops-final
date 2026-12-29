# ============================================================
# schemas.py —— Pydantic 資料格式契約（請求與回應的規格書）
# ============================================================
from typing import Optional
from pydantic import BaseModel, Field


class Song(BaseModel):
    song_id: str
    title: str
    artist: str
    genre: Optional[str] = None

    class Config:
        from_attributes = True


class SongWithFeatures(Song):
    danceability: float
    energy: float
    valence: float
    tempo: float
    acousticness: float
    speechiness: float = 0.05
    instrumentalness: float = 0.05
    loudness: float = -8.0
    popularity: Optional[int] = 0


class AudioFeaturesInput(BaseModel):
    """8 項標準 Spotify 音訊特徵，對應 Chapter 8 MLflow Signature 與 Chapter 9 BentoML API。"""
    danceability: float = Field(..., ge=0.0, le=1.0, description="舞曲感 (0~1)")
    energy: float = Field(..., ge=0.0, le=1.0, description="能量感 (0~1)")
    valence: float = Field(..., ge=0.0, le=1.0, description="正向情緒 (0~1)")
    tempo: float = Field(..., ge=40.0, le=220.0, description="節奏 BPM (40~220)")
    acousticness: float = Field(..., ge=0.0, le=1.0, description="原聲/不插電感 (0~1)")
    speechiness: float = Field(..., ge=0.0, le=1.0, description="人聲說唱比例 (0~1)")
    instrumentalness: float = Field(..., ge=0.0, le=1.0, description="純樂器比例 (0~1)")
    loudness: float = Field(..., ge=-40.0, le=5.0, description="響度 dB (-40~5)")


class ClassifySongRequest(AudioFeaturesInput):
    """新歌分類請求：可選擇是否直接把預測完的新歌上架寫入資料庫與 Qdrant 向量庫。"""
    title: Optional[str] = Field(default=None, description="選填：歌名（勾選儲存時必填）")
    artist: Optional[str] = Field(default=None, description="選填：歌手（勾選儲存時必填）")
    save_to_db: bool = Field(default=False, description="是否同步儲存至資料庫與 Qdrant")


class ClassifySongResponse(BaseModel):
    predicted_genre: str
    confidence: float
    probabilities: dict[str, float]
    model_source: str
    model_tag: Optional[str] = None
    latency_ms: float
    saved_song_id: Optional[str] = None
