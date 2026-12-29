# ============================================================
# vector_store.py —— Qdrant 向量資料庫管理（Chapter 7.3）
# ============================================================
# 生活比喻：
#   如果 PostgreSQL 是照「編號與書名」整齊排列的傳統書架，
#   Qdrant 就是一間「依內容氣質放位置」的魔法書庫：
#   相似曲風的歌、或品味接近的使用者，在空間裡會住得特別近，
#   查起來又快又準。
#
# 雙模式設計：
#   1. 若 .env 有設 QDRANT_URL（與選填 QDRANT_API_KEY）→ 連線 Qdrant Cloud 雲端叢集
#   2. 若留空 → 自動使用本機磁碟持久化 ./qdrant_storage（免 Docker 也能完整執行向量檢索）
#
# API 版本避坑：
#   qdrant-client >= 1.12 統一使用 client.query_points() 取代舊版 client.search()。
# ------------------------------------------------------------

import uuid
from typing import Any
import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import (
    FEATURE_COLS,
    QDRANT_COLLECTION_SONGS,
    QDRANT_COLLECTION_USERS,
    get_qdrant_api_key,
    get_qdrant_local_path,
    get_qdrant_mode,
    get_qdrant_url,
)
from .seed import features_table, listening_table, songs_table

# 單例快取，避免本地 path 模式重複開鎖產生 lock file 衝突
_qdrant_client_instance: QdrantClient | None = None
_feature_scaler_stats: dict[str, Any] | None = None


def get_qdrant_client() -> QdrantClient:
    """取得全域 QdrantClient 單例（自動判斷 Cloud 或本地持久化）。"""
    global _qdrant_client_instance
    if _qdrant_client_instance is not None:
        return _qdrant_client_instance

    url = get_qdrant_url()
    if url:
        api_key = get_qdrant_api_key()
        _qdrant_client_instance = QdrantClient(url=url, api_key=api_key, timeout=20)
    else:
        local_path = get_qdrant_local_path()
        _qdrant_client_instance = QdrantClient(path=str(local_path))
    return _qdrant_client_instance


def _id_to_uuid(original_id: str) -> str:
    """Qdrant point ID 建議用 UUID，以固定 namespace 轉出確保可重複覆寫（upsert）。"""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"music-mlops:{original_id}"))


def _compute_normalized_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    X_norm = (X - mean) / std
    return X_norm, mean, std


def ensure_collection(client: QdrantClient, name: str, vector_size: int) -> None:
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )
    try:
        client.create_payload_index(
            collection_name=name,
            field_name="original_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    except Exception:
        pass


def sync_all_vectors_from_db(db: Session, client: QdrantClient | None = None, force: bool = False) -> dict[str, int]:
    """
    將資料庫中的歌曲特徵向量與使用者聽歌品味向量同步至 Qdrant。
    對應課本 4.3.4 與 7.3.2（上傳資料到 Qdrant Cloud）。
    """
    global _feature_scaler_stats
    qc = client or get_qdrant_client()

    # 1. 讀出所有歌曲與音訊特徵
    song_rows = db.execute(
        select(
            songs_table.c.song_id,
            songs_table.c.title,
            songs_table.c.artist,
            songs_table.c.genre,
            *[features_table.c[c] for c in FEATURE_COLS],
        )
        .select_from(songs_table)
        .join(features_table, songs_table.c.song_id == features_table.c.song_id)
        .order_by(songs_table.c.song_id)
    ).mappings().all()

    if not song_rows:
        return {"songs_upserted": 0, "users_upserted": 0}

    song_df = pd.DataFrame([dict(r) for r in song_rows])
    X_norm, mean, std = _compute_normalized_matrix(song_df)
    _feature_scaler_stats = {"mean": mean, "std": std}

    # --- 同步歌曲特徵向量 Collection: song_features ---
    ensure_collection(qc, QDRANT_COLLECTION_SONGS, len(FEATURE_COLS))
    existing_songs = qc.count(collection_name=QDRANT_COLLECTION_SONGS, exact=True).count
    songs_upserted = 0
    if force or existing_songs < len(song_df):
        points = [
            models.PointStruct(
                id=_id_to_uuid(row["song_id"]),
                vector=X_norm[i].tolist(),
                payload={
                    "original_id": row["song_id"],
                    "title": row["title"],
                    "artist": row["artist"],
                    "genre": row["genre"],
                },
            )
            for i, row in song_df.iterrows()
        ]
        # 分批寫入避免一次 payload 過大
        batch_size = 100
        for start in range(0, len(points), batch_size):
            qc.upsert(
                collection_name=QDRANT_COLLECTION_SONGS,
                points=points[start:start + batch_size],
            )
        songs_upserted = len(points)

    # --- 同步使用者品味向量 Collection: user_song_vectors ---
    listen_rows = db.execute(select(listening_table)).mappings().all()
    users_upserted = 0
    if listen_rows:
        hist_df = pd.DataFrame([dict(r) for r in listen_rows])
        all_song_ids = song_df["song_id"].tolist()
        matrix = (
            hist_df.pivot_table(
                index="user_id",
                columns="song_id",
                values="play_count",
                aggfunc="sum",
                fill_value=0.0,
            )
            .reindex(columns=all_song_ids, fill_value=0.0)
        )
        vec_dim = matrix.shape[1]
        # 若維度改變（例如新增了新歌），重建 collection 以確保維度一致
        need_recreate = False
        if qc.collection_exists(QDRANT_COLLECTION_USERS):
            info = qc.get_collection(QDRANT_COLLECTION_USERS)
            current_size = info.config.params.vectors.size
            if current_size != vec_dim:
                need_recreate = True
        if need_recreate:
            qc.delete_collection(QDRANT_COLLECTION_USERS)

        ensure_collection(qc, QDRANT_COLLECTION_USERS, vec_dim)
        existing_users = qc.count(collection_name=QDRANT_COLLECTION_USERS, exact=True).count
        if force or need_recreate or existing_users < len(matrix):
            # 對播放次數取 log1p 平滑，避免單首神曲洗掉其他品味訊號
            user_points = []
            for user_id, row in matrix.iterrows():
                vec = np.log1p(row.to_numpy(dtype=np.float32))
                user_points.append(
                    models.PointStruct(
                        id=_id_to_uuid(str(user_id)),
                        vector=vec.tolist(),
                        payload={"original_id": str(user_id)},
                    )
                )
            for start in range(0, len(user_points), 50):
                qc.upsert(
                    collection_name=QDRANT_COLLECTION_USERS,
                    points=user_points[start:start + 50],
                )
            users_upserted = len(user_points)

    return {"songs_upserted": songs_upserted, "users_upserted": users_upserted}


def upsert_single_song_vector(
    db: Session,
    song_id: str,
    title: str,
    artist: str,
    genre: str,
    features: dict[str, float],
) -> None:
    """當新歌經過 BentoML 預測曲風並上架後，同步更新到 Qdrant 歌曲向量庫。"""
    global _feature_scaler_stats
    qc = get_qdrant_client()
    if _feature_scaler_stats is None:
        feat_rows = db.execute(select(*[features_table.c[c] for c in FEATURE_COLS])).mappings().all()
        df = pd.DataFrame([dict(r) for r in feat_rows])
        _, mean, std = _compute_normalized_matrix(df)
        _feature_scaler_stats = {"mean": mean, "std": std}

    vec_raw = np.array([float(features[c]) for c in FEATURE_COLS], dtype=np.float32)
    vec_norm = (vec_raw - _feature_scaler_stats["mean"]) / _feature_scaler_stats["std"]

    ensure_collection(qc, QDRANT_COLLECTION_SONGS, len(FEATURE_COLS))
    qc.upsert(
        collection_name=QDRANT_COLLECTION_SONGS,
        points=[
            models.PointStruct(
                id=_id_to_uuid(song_id),
                vector=vec_norm.tolist(),
                payload={
                    "original_id": song_id,
                    "title": title,
                    "artist": artist,
                    "genre": genre,
                },
            )
        ],
    )


def _fetch_vector_by_id(qc: QdrantClient, collection_name: str, original_id: str) -> Any | None:
    """
    優先透過確定性 UUID 主鍵 O(1) 取出向量（不受 Qdrant Cloud Strict Mode 未建欄位索引限制）；
    查無結果時才退回 scroll 條件過濾。
    """
    try:
        pts = qc.retrieve(
            collection_name=collection_name,
            ids=[_id_to_uuid(original_id)],
            with_vectors=True,
            with_payload=True,
        )
        if pts and pts[0].vector is not None:
            return pts[0].vector
    except Exception:
        pass

    records, _ = qc.scroll(
        collection_name=collection_name,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="original_id",
                    match=models.MatchValue(value=original_id),
                )
            ]
        ),
        limit=1,
        with_vectors=True,
        with_payload=True,
    )
    if not records:
        return None
    return records[0].vector


def search_similar_songs_qdrant(song_id: str, limit: int = 10) -> list[dict[str, Any]]:
    """從 Qdrant 的 song_features 集合取出目標歌曲向量並執行餘弦近鄰搜尋。"""
    qc = get_qdrant_client()
    if not qc.collection_exists(QDRANT_COLLECTION_SONGS):
        return []

    query_vec = _fetch_vector_by_id(qc, QDRANT_COLLECTION_SONGS, song_id)
    if query_vec is None:
        return []

    resp = qc.query_points(
        collection_name=QDRANT_COLLECTION_SONGS,
        query=query_vec,
        limit=limit + 1,
        with_payload=True,
    )

    results = []
    for pt in resp.points:
        payload = pt.payload or {}
        if payload.get("original_id") == song_id:
            continue
        results.append({
            "song_id": payload.get("original_id"),
            "title": payload.get("title"),
            "artist": payload.get("artist"),
            "genre": payload.get("genre"),
            "qdrant_score": round(float(pt.score), 4),
        })
        if len(results) >= limit:
            break
    return results


def find_similar_users_qdrant(user_id: str, limit: int = 5) -> list[dict[str, Any]]:
    """對應課本 5.2.4 / 7.3：在 Qdrant 的 user_song_vectors 找出最相近的使用者。"""
    qc = get_qdrant_client()
    if not qc.collection_exists(QDRANT_COLLECTION_USERS):
        return []

    query_vec = _fetch_vector_by_id(qc, QDRANT_COLLECTION_USERS, user_id)
    if query_vec is None:
        return []

    resp = qc.query_points(
        collection_name=QDRANT_COLLECTION_USERS,
        query=query_vec,
        limit=limit + 1,
        with_payload=True,
    )
    similar = []
    for pt in resp.points:
        uid = (pt.payload or {}).get("original_id")
        if uid and uid != user_id:
            similar.append({"user_id": uid, "similarity": round(float(pt.score), 4)})
        if len(similar) >= limit:
            break
    return similar


def get_qdrant_status() -> dict[str, Any]:
    """回傳目前 Qdrant 連線模式與各 Collection 資料筆數，供助教檢視頁面使用。"""
    mode = get_qdrant_mode()
    url = get_qdrant_url()
    try:
        qc = get_qdrant_client()
        songs_count = qc.count(QDRANT_COLLECTION_SONGS, exact=True).count if qc.collection_exists(QDRANT_COLLECTION_SONGS) else 0
        users_count = qc.count(QDRANT_COLLECTION_USERS, exact=True).count if qc.collection_exists(QDRANT_COLLECTION_USERS) else 0
        return {
            "connected": True,
            "mode": mode,
            "endpoint": url if url else f"local:{get_qdrant_local_path()}",
            "collections": {
                QDRANT_COLLECTION_SONGS: songs_count,
                QDRANT_COLLECTION_USERS: users_count,
            },
        }
    except Exception as e:
        return {
            "connected": False,
            "mode": mode,
            "endpoint": url or "local",
            "error": str(e),
            "collections": {},
        }
