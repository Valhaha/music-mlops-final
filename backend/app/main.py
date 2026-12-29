# ============================================================
# main.py —— FastAPI 後端服務主入口（整合期中推薦 + 期末 Ch7/Ch8/Ch9）
# ============================================================
# 生活比喻：
#   這裡是整間音樂公司的「總櫃台」。
#   前台（Streamlit）點餐後，總櫃台會視需求：
#     - 去關聯倉庫（PostgreSQL / SQLite）拿歌曲與播放紀錄
#     - 去向量檔案櫃（Qdrant Cloud / 本地）找氣質相近的歌或用戶
#     - 去實驗室（MLflow）調閱模型履歷與 Signature 門禁紀錄
#     - 去便當盒（BentoML :3000）請打包好的分類模型做即時預測
# ------------------------------------------------------------

import time
from contextlib import asynccontextmanager

import requests
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import mlflow_tracking, recommender
from .config import (
    BENTOML_URL,
    FEATURE_COLS,
    MLOPS_CONFUSION_MATRIX_PATH,
    get_database_mode,
    get_mlflow_tracking_uri,
)
from .database import get_db, SessionLocal
from .schemas import ClassifySongRequest, ClassifySongResponse, Song, SongWithFeatures
from .seed import features_table, listening_table, seed_if_empty, songs_table
from .vector_store import (
    get_qdrant_status,
    search_similar_songs_qdrant,
    sync_all_vectors_from_db,
    upsert_single_song_vector,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 開機自動建立資料表與補齊種子資料（第一次啟動無須手動操作）
    seed_if_empty()
    # 自動同步歌曲與使用者向量至 Qdrant（連線失敗不阻擋 API 啟動）
    try:
        with SessionLocal() as db:
            sync_all_vectors_from_db(db)
    except Exception as exc:
        print(f"[startup] Qdrant 向量同步略過（稍後可重試）：{exc}")
    yield


app = FastAPI(
    title="智慧音樂搜尋、推薦與曲風分類 MLOps API",
    description="整合 Chapter 7（Render PostgreSQL + FastAPI + Qdrant Cloud）、Chapter 8（MLflow Tracking & Signature + Docker）與 Chapter 9（BentoML）。",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_bentoml_health() -> dict:
    try:
        r = requests.post(f"{BENTOML_URL}/model_info", json={}, timeout=2.5)
        if r.status_code == 200:
            return {"online": True, "url": BENTOML_URL, "info": r.json()}
        return {"online": False, "url": BENTOML_URL, "status_code": r.status_code}
    except Exception as exc:
        return {"online": False, "url": BENTOML_URL, "error": str(exc)}


# ============================================================
# 基礎健康檢查與統計
# ============================================================
@app.get("/")
def root():
    return {
        "message": "智慧音樂 MLOps 後端正常運作中！互動式文件請開 /docs",
        "database_mode": get_database_mode(),
        "version": "2.0.0",
    }


@app.get("/stats")
def stats(db: Session = Depends(get_db)):
    n_songs = db.execute(select(func.count()).select_from(songs_table)).scalar()
    n_users = db.execute(select(func.count(func.distinct(listening_table.c.user_id)))).scalar()
    n_listens = db.execute(select(func.count()).select_from(listening_table)).scalar()
    genres = db.execute(
        select(songs_table.c.genre, func.count().label("cnt"))
        .group_by(songs_table.c.genre)
        .order_by(songs_table.c.genre)
    ).mappings().all()
    return {
        "songs": n_songs,
        "users": n_users,
        "listens": n_listens,
        "genres": [dict(g) for g in genres],
    }


# ============================================================
# Chapter 7：雲端環境狀態與 Qdrant 向量檢索端點
# ============================================================
@app.get("/cloud/status", tags=["Chapter 7 - Cloud & Qdrant"])
def cloud_status():
    """查看 PostgreSQL / Qdrant Cloud / MLflow / BentoML 四大元件的即時連線狀態。"""
    return {
        "database": {"mode": get_database_mode()},
        "qdrant": get_qdrant_status(),
        "mlflow": {
            "tracking_uri": get_mlflow_tracking_uri(),
            "ready": mlflow_tracking.load_mlflow_summary().get("ready", False),
        },
        "bentoml": _check_bentoml_health(),
    }


@app.post("/qdrant/sync", tags=["Chapter 7 - Cloud & Qdrant"])
def qdrant_sync(force: bool = False, db: Session = Depends(get_db)):
    """手動觸發將資料庫歌曲與使用者向量同步至 Qdrant。"""
    result = sync_all_vectors_from_db(db, force=force)
    return {"status": "ok", **result, "qdrant": get_qdrant_status()}


@app.get("/qdrant/similar/{song_id}", tags=["Chapter 7 - Cloud & Qdrant"])
def qdrant_similar_songs(song_id: str, limit: int = 10):
    """透過 Qdrant song_features 向量集合執行餘弦相似度搜尋。"""
    results = search_similar_songs_qdrant(song_id, limit=limit)
    if not results:
        raise HTTPException(status_code=404, detail="找不到該歌曲向量，請先確認 Qdrant 已同步。")
    return {"song_id": song_id, "results": results}


@app.get("/qdrant/recommend/{user_id}", tags=["Chapter 7 - Cloud & Qdrant"])
def qdrant_recommend_for_user(user_id: str, limit: int = 10, db: Session = Depends(get_db)):
    """對應課本 5.2.4 / 7.3：利用 Qdrant 找品味相似的使用者，再回資料庫推薦歌曲。"""
    data = recommender.qdrant_user_recommend(db, user_id, limit=limit)
    if not data["similar_users"]:
        raise HTTPException(status_code=404, detail="在 Qdrant 找不到該使用者的品味向量。")
    return data


# ============================================================
# Chapter 8：MLflow Tracking & Signature 端點
# ============================================================
@app.get("/mlflow/summary", tags=["Chapter 8 - MLflow"])
def mlflow_summary():
    """回傳 3 組曲風分類模型實驗指標比較、@champion 版本與 Signature 規格。"""
    return mlflow_tracking.load_mlflow_summary()


@app.get("/mlflow/confusion-matrix", tags=["Chapter 8 - MLflow"])
def mlflow_confusion_matrix():
    """回傳最佳曲風分類模型的混淆矩陣圖檔。"""
    if not MLOPS_CONFUSION_MATRIX_PATH.exists():
        raise HTTPException(status_code=404, detail="尚未產出混淆矩陣圖檔。")
    return FileResponse(MLOPS_CONFUSION_MATRIX_PATH, media_type="image/png")


@app.post("/mlflow/verify-signature", tags=["Chapter 8 - MLflow"])
def mlflow_verify_signature():
    """現場實測：合規輸入通過預測 vs 錯誤欄位遭 MLflow Signature 自動攔截。"""
    return mlflow_tracking.run_signature_verification()


# ============================================================
# Chapter 9：BentoML 模型分類推論串接（支援新歌上架同步存 DB + Qdrant）
# ============================================================
@app.post("/classify", response_model=ClassifySongResponse, tags=["Chapter 9 - BentoML"])
def classify_song(req: ClassifySongRequest, db: Session = Depends(get_db)):
    """
    將 8 項音訊特徵送往 BentoML (:3000/predict) 進行曲風分類。
    若 BentoML 服務尚未啟動，會清楚提示並自動退回 MLflow @champion 模型備援推論。
    """
    features = {col: float(getattr(req, col)) for col in FEATURE_COLS}
    t0 = time.perf_counter()

    predicted_genre = ""
    confidence = 0.0
    probabilities: dict[str, float] = {}
    model_source = "bentoml"
    model_tag = None

    # 優先呼叫 Chapter 9 的 BentoML 推論服務
    try:
        resp = requests.post(
            f"{BENTOML_URL}/predict",
            json={"features": features},
            timeout=5.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        predicted_genre = payload["predicted_genre"]
        confidence = float(payload["confidence"])
        probabilities = payload["probabilities"]
        model_tag = payload.get("model_tag")
    except Exception:
        # 備援模式：直接載入 Chapter 8 的 MLflow @champion 模型
        model_source = "mlflow_fallback (BentoML 未啟動)"
        try:
            import mlflow
            import pandas as pd
            from .config import MLFLOW_CHAMPION_ALIAS, MLFLOW_REGISTERED_MODEL_NAME

            mlflow.set_tracking_uri(get_mlflow_tracking_uri())
            uri = f"models:/{MLFLOW_REGISTERED_MODEL_NAME}@{MLFLOW_CHAMPION_ALIAS}"
            sk_model = mlflow.sklearn.load_model(uri)
            df_in = pd.DataFrame([features], columns=FEATURE_COLS)
            predicted_genre = str(sk_model.predict(df_in)[0])
            probs = sk_model.predict_proba(df_in)[0]
            classes = [str(c) for c in sk_model.classes_]
            probabilities = {c: round(float(p), 4) for c, p in sorted(zip(classes, probs), key=lambda kv: kv[1], reverse=True)}
            confidence = round(float(max(probs)), 4)
            model_tag = uri
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"BentoML 與 MLflow 備援模型皆無法使用，請先啟動 BentoML 或執行訓練腳本：{exc}",
            )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # 選填：將這首新歌連同預測曲風存入資料庫與 Qdrant 向量庫
    saved_song_id = None
    if req.save_to_db:
        title = (req.title or "未命名新歌").strip()
        artist = (req.artist or "未知歌手").strip()
        total = db.execute(select(func.count()).select_from(songs_table)).scalar() or 0
        saved_song_id = f"song_new_{total + 1:03d}"
        db.execute(
            songs_table.insert().values(
                song_id=saved_song_id,
                title=title,
                artist=artist,
                genre=predicted_genre,
            )
        )
        db.execute(
            features_table.insert().values(
                song_id=saved_song_id,
                **features,
            )
        )
        db.commit()
        try:
            upsert_single_song_vector(db, saved_song_id, title, artist, predicted_genre, features)
        except Exception as exc:
            print(f"[classify] 新歌寫入 Qdrant 向量庫略過：{exc}")

    return ClassifySongResponse(
        predicted_genre=predicted_genre,
        confidence=confidence,
        probabilities=probabilities,
        model_source=model_source,
        model_tag=model_tag,
        latency_ms=latency_ms,
        saved_song_id=saved_song_id,
    )


# ============================================================
# 原有期中專題端點（搜尋 / 熱門榜 / 推薦 / 歌曲詳情）
# ============================================================
@app.get("/search", response_model=list[Song])
def search(q: str = Query(..., min_length=1), limit: int = 20, db: Session = Depends(get_db)):
    pattern = f"%{q.lower()}%"
    rows = db.execute(
        select(songs_table.c.song_id, songs_table.c.title, songs_table.c.artist, songs_table.c.genre)
        .where(
            func.lower(songs_table.c.title).like(pattern)
            | func.lower(songs_table.c.artist).like(pattern)
            | func.lower(songs_table.c.genre).like(pattern)
        )
        .limit(limit)
    ).mappings().all()
    return [dict(r) for r in rows]


@app.get("/popular", response_model=list[dict])
def popular(limit: int = 10, db: Session = Depends(get_db)):
    return recommender.popular_songs(db, limit)


@app.get("/song/{song_id}", response_model=SongWithFeatures)
def get_song(song_id: str, db: Session = Depends(get_db)):
    row = db.execute(
        select(
            songs_table.c.song_id,
            songs_table.c.title,
            songs_table.c.artist,
            songs_table.c.genre,
            *[features_table.c[c] for c in FEATURE_COLS],
            func.coalesce(func.sum(listening_table.c.play_count), 0).label("popularity"),
        )
        .select_from(songs_table)
        .join(features_table, songs_table.c.song_id == features_table.c.song_id, isouter=True)
        .join(listening_table, songs_table.c.song_id == listening_table.c.song_id, isouter=True)
        .where(songs_table.c.song_id == song_id)
        .group_by(
            songs_table.c.song_id,
            songs_table.c.title,
            songs_table.c.artist,
            songs_table.c.genre,
            *[features_table.c[c] for c in FEATURE_COLS],
        )
    ).mappings().first()
    if not row:
        raise HTTPException(status_code=404, detail="找不到這首歌")
    return dict(row)


@app.get("/recommend/similar/{song_id}", response_model=list[dict])
def similar(song_id: str, method: str = "hybrid", limit: int = 10, db: Session = Depends(get_db)):
    if method == "content":
        result = recommender.content_recommend(db, song_id, limit)
    elif method == "collaborative":
        result = recommender.collaborative_recommend(db, song_id, limit)
    else:
        c1 = recommender.content_recommend(db, song_id, limit * 3)
        c2 = recommender.collaborative_recommend(db, song_id, limit * 3)
        merged: dict[str, dict] = {}
        for it in c1:
            merged[it["song_id"]] = it.copy()
            merged[it["song_id"]]["score"] = it.get("similarity", 0) * 0.5
        for it in c2:
            if it["song_id"] in merged:
                merged[it["song_id"]]["score"] += it.get("similarity", 0) * 0.5
            else:
                merged[it["song_id"]] = it.copy()
                merged[it["song_id"]]["score"] = it.get("similarity", 0) * 0.5
        result = sorted(merged.values(), key=lambda x: x.get("score", 0), reverse=True)[:limit]

    mlflow_tracking.log_recommendation(method, song_id, limit, len(result))
    return result


@app.get("/recommend/user/{user_id}", response_model=list[dict])
def recommend_for_user(user_id: str, limit: int = 10, db: Session = Depends(get_db)):
    result = recommender.user_recommend(db, user_id, limit)
    mlflow_tracking.log_recommendation("user", user_id, limit, len(result))
    return result


@app.get("/users", response_model=list[dict])
def list_users(db: Session = Depends(get_db)):
    rows = db.execute(
        select(listening_table.c.user_id, func.count().label("n_songs"))
        .group_by(listening_table.c.user_id)
        .order_by(listening_table.c.user_id)
    ).mappings().all()
    return [dict(r) for r in rows]


@app.get("/songs", response_model=list[Song])
def list_songs(db: Session = Depends(get_db)):
    rows = db.execute(
        select(songs_table.c.song_id, songs_table.c.title, songs_table.c.artist, songs_table.c.genre)
        .order_by(songs_table.c.song_id)
    ).mappings().all()
    return [dict(r) for r in rows]
