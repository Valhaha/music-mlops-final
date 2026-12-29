# ============================================================
# recommender.py —— 音樂推薦核心演算法
# ============================================================
# 完整保留期中 4 大推薦演算法（熱門、內容式、協同過濾、個人化），
# 並新增第 5 種：Qdrant 向量資料庫相似品味使用者推薦（對應課本 Ch5/Ch7）。
# ------------------------------------------------------------

import numpy as np
import pandas as pd
from sqlalchemy import select, func

from .config import FEATURE_COLS
from .seed import songs_table, features_table, listening_table
from .vector_store import find_similar_users_qdrant


def cosine_similarity(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """計算兩組向量矩陣的餘弦相似度（方向越接近越接近 1）。"""
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return A_norm @ B_norm.T


def popular_songs(db, limit: int = 10) -> list[dict]:
    rows = db.execute(
        select(
            songs_table.c.song_id,
            songs_table.c.title,
            songs_table.c.artist,
            songs_table.c.genre,
            func.coalesce(func.sum(listening_table.c.play_count), 0).label("plays"),
        )
        .select_from(songs_table)
        .join(listening_table, songs_table.c.song_id == listening_table.c.song_id, isouter=True)
        .group_by(songs_table.c.song_id, songs_table.c.title, songs_table.c.artist, songs_table.c.genre)
        .order_by(func.sum(listening_table.c.play_count).desc())
        .limit(limit)
    ).mappings().all()
    return [dict(r) for r in rows]


def content_recommend(db, song_id: str, limit: int = 10) -> list[dict]:
    feature_rows = db.execute(select(features_table)).mappings().all()
    df = pd.DataFrame([dict(r) for r in feature_rows])
    if df.empty:
        return []

    X = df[FEATURE_COLS].to_numpy(dtype=float)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)

    idx = df.index[df["song_id"] == song_id].tolist()
    if not idx:
        return []
    sims = cosine_similarity(X[idx[0]][None, :], X)[0]

    order = np.argsort(sims)[::-1]
    result = []
    for i in order:
        sid = df.iloc[i]["song_id"]
        if sid == song_id:
            continue
        result.append({"song_id": sid, "similarity": round(float(sims[i]), 4)})
        if len(result) >= limit:
            break
    return _attach_song_info(db, result)


def collaborative_recommend(db, song_id: str, limit: int = 10) -> list[dict]:
    rows = db.execute(select(listening_table)).mappings().all()
    hist = pd.DataFrame([dict(r) for r in rows])
    if hist.empty:
        return []

    matrix = hist.pivot_table(
        index="user_id", columns="song_id", values="play_count", aggfunc="sum"
    ).fillna(0)
    if song_id not in matrix.columns:
        return []

    sim_matrix = cosine_similarity(matrix.T.to_numpy(), matrix.T.to_numpy())
    song_cols = list(matrix.columns)
    sims = sim_matrix[song_cols.index(song_id)]

    order = np.argsort(sims)[::-1]
    result = []
    for i in order:
        sid = song_cols[i]
        if sid == song_id:
            continue
        result.append({"song_id": sid, "similarity": round(float(sims[i]), 4)})
        if len(result) >= limit:
            break
    return _attach_song_info(db, result)


def user_recommend(db, user_id: str, limit: int = 10) -> list[dict]:
    rows = db.execute(select(listening_table)).mappings().all()
    hist = pd.DataFrame([dict(r) for r in rows])
    if hist.empty:
        return []

    matrix = hist.pivot_table(
        index="user_id", columns="song_id", values="play_count", aggfunc="sum"
    ).fillna(0)
    if user_id not in matrix.index:
        return []

    listened = matrix.loc[user_id]
    listened = listened[listened > 0].index.tolist()

    sim_matrix = cosine_similarity(matrix.T.to_numpy(), matrix.T.to_numpy())
    song_cols = list(matrix.columns)

    scores: dict[str, float] = {}
    for sid in listened:
        idx = song_cols.index(sid)
        weight = float(matrix.loc[user_id, sid])
        for j, other in enumerate(song_cols):
            if other in listened:
                continue
            scores[other] = scores.get(other, 0.0) + float(sim_matrix[idx, j]) * weight

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    result = [{"song_id": sid, "score": round(float(sc), 4)} for sid, sc in ranked]
    return _attach_song_info(db, result)


def qdrant_user_recommend(db, user_id: str, limit: int = 10) -> dict:
    """
    對應課本 5.2.4 & 7.3：
      1. 到 Qdrant user_song_vectors 找出品味最相近的 5 位使用者
      2. 從 PostgreSQL/SQLite 查出這些鄰居常聽但本使用者還沒聽過的歌
      3. 加權計算推薦分數並回傳
    """
    similar_users = find_similar_users_qdrant(user_id, limit=5)
    if not similar_users:
        return {"user_id": user_id, "similar_users": [], "recommendations": []}

    user_rows = db.execute(
        select(listening_table.c.song_id).where(listening_table.c.user_id == user_id)
    ).scalars().all()
    user_history = set(user_rows)

    candidate_scores: dict[str, float] = {}
    for su in similar_users:
        uid = su["user_id"]
        sim_w = float(su["similarity"])
        neighbor_rows = db.execute(
            select(listening_table.c.song_id, listening_table.c.play_count)
            .where(listening_table.c.user_id == uid)
        ).all()
        for sid, plays in neighbor_rows:
            if sid in user_history:
                continue
            candidate_scores[sid] = candidate_scores.get(sid, 0.0) + sim_w * float(np.log1p(plays))

    ranked = sorted(candidate_scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    recs = [{"song_id": sid, "qdrant_rec_score": round(float(sc), 4)} for sid, sc in ranked]
    recs = _attach_song_info(db, recs)
    return {
        "user_id": user_id,
        "similar_users": similar_users,
        "recommendations": recs,
    }


def _attach_song_info(db, items: list[dict]) -> list[dict]:
    ids = [it["song_id"] for it in items]
    if not ids:
        return items
    rows = db.execute(
        select(songs_table.c.song_id, songs_table.c.title, songs_table.c.artist, songs_table.c.genre)
        .where(songs_table.c.song_id.in_(ids))
    ).mappings().all()
    info = {r["song_id"]: dict(r) for r in rows}
    for it in items:
        it.update(info.get(it["song_id"], {}))
    return items
