# ============================================================
# seed.py —— 產生示範音樂資料集（Million Song + Spotify 特徵結構）
# ============================================================
# 延續期中專題的 6 大曲風設計，期末擴充至：
#   - 360 首歌曲（6 種曲風 × 60 首），讓 Chapter 8 機器學習分類更有統計說服力
#   - 8 項 Spotify 音訊特徵（新增 speechiness / instrumentalness / loudness）
#   - 100 位模擬使用者聆聽紀錄（依品味加權抽樣）
#   - 固定亂數種子 random_state=42，確保每次展示結果一致可重現
# ------------------------------------------------------------

import random
import numpy as np
import pandas as pd

from sqlalchemy import Table, Column, String, Integer, Float, MetaData, PrimaryKeyConstraint
from sqlalchemy import select, func

from .database import engine, SessionLocal

random.seed(42)
np.random.seed(42)

metadata = MetaData()

songs_table = Table(
    "songs", metadata,
    Column("song_id", String, primary_key=True),
    Column("title", String, index=True),
    Column("artist", String),
    Column("genre", String, index=True),
)

listening_table = Table(
    "listening_history", metadata,
    Column("user_id", String, index=True),
    Column("song_id", String, index=True),
    Column("play_count", Integer),
    PrimaryKeyConstraint("user_id", "song_id"),
)

features_table = Table(
    "spotify_features", metadata,
    Column("song_id", String, primary_key=True),
    Column("danceability", Float),
    Column("energy", Float),
    Column("valence", Float),
    Column("tempo", Float),
    Column("acousticness", Float),
    Column("speechiness", Float),
    Column("instrumentalness", Float),
    Column("loudness", Float),
)

# 6 大曲風的 8 項音訊特徵基準與適度標準差（保留真實邊界重疊，避免分類器變成無聊的 100%）
# 格式：曲風 -> (danceability, energy, valence, tempo, acousticness, speechiness, instrumentalness, loudness)
GENRE_PROFILES = {
    "電子音樂": (0.79, 0.88, 0.56, 128.0, 0.08, 0.08, 0.45, -5.0),
    "搖滾":     (0.53, 0.83, 0.50, 122.0, 0.16, 0.06, 0.14, -5.5),
    "嘻哈":     (0.81, 0.69, 0.55,  94.0, 0.19, 0.28, 0.03, -6.5),
    "流行":     (0.73, 0.72, 0.71, 114.0, 0.26, 0.09, 0.03, -6.0),
    "爵士":     (0.45, 0.36, 0.56,  86.0, 0.76, 0.06, 0.52, -14.0),
    "民謠":     (0.49, 0.42, 0.54,  98.0, 0.81, 0.05, 0.14, -12.0),
}

# 各特徵標準差（特意適度放寬，讓不同模型如 LR / RF / GB 能展現鑑別力差異）
FEATURE_STDS = (0.11, 0.11, 0.14, 14.0, 0.14, 0.08, 0.18, 2.8)

NAME_WORDS = {
    "電子音樂": (["霓虹", "電光", "午夜", "脈動", "星塵", "量子", "極光", "超音"], ["派對", "律動", "訊號", "銀河", "能量", "頻率", "迴響", "浪潮"]),
    "搖滾":     (["狂野", "自由", "烈焰", "破曉", "叛逆", "鋼鐵", "轟鳴", "荒原"], ["公路", "吶喊", "心跳", "雷鳴", "旅途", "吉他", "風暴", "燃燒"]),
    "嘻哈":     (["街頭", "節奏", "黃金", "城市", "派對", "夜行", "霓光", "地下"], ["韻腳", "街角", "鼓點", "夜晚", "火焰", "詩篇", "脈搏", "舞台"]),
    "流行":     (["甜蜜", "心動", "夏日", "夢幻", "純真", "微甜", "閃耀", "蔚藍"], ["告白", "心跳", "星空", "戀曲", "約定", "旋律", "微光", "晴天"]),
    "爵士":     (["慵懶", "藍調", "微醺", "黃昏", "靜謐", "絲絨", "午茶", "復古"], ["夜曲", "煙霧", "月光", "咖啡", "海風", "薩克斯", "街燈", "黑膠"]),
    "民謠":     (["溫暖", "回憶", "山谷", "遠方", "晨光", "秋日", "木屋", "清澈"], ["歌謠", "旅人", "稻田", "微風", "日記", "木吉他", "小徑", "營火"]),
}

ARTIST_NAMES = {
    "電子音樂": ["DJ Nova", "Pulse", "Neon Wave", "Syntho"],
    "搖滾":     ["The Iron Road", "Wildfire", "Stone Echo", "Volt Band"],
    "嘻哈":     ["MC Flow", "King Verse", "Lil Rhythm", "Urban Beat"],
    "流行":     ["Mia Chen", "Star Pop", "Jaden", "Sunny Lin"],
    "爵士":     ["Blue Note Trio", "Smooth Cat", "Ella Quartet", "Velvet Swing"],
    "民謠":     ["Mountain River", "Old Pine", "Willow", "Morning Folk"],
}


def build_song_df(songs_per_genre: int = 60, seed: int = 42) -> pd.DataFrame:
    """產生 360 首歌曲與 8 項 Spotify 音訊特徵的 DataFrame。"""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    rows = []
    song_id = 0
    for genre, profile in GENRE_PROFILES.items():
        d, e, v, t, a, sp, ins, loud = profile
        sd, se, sv, st, sa, ssp, sins, sloud = FEATURE_STDS
        adj_list, noun_list = NAME_WORDS[genre]
        for idx in range(songs_per_genre):
            adj = rng.choice(adj_list)
            noun = rng.choice(noun_list)
            artist = rng.choice(ARTIST_NAMES[genre])
            # 偶爾加上副標序號避免過多重名
            suffix = f" #{idx // 15 + 1}" if idx >= 15 else ""
            rows.append({
                "song_id": f"song_{song_id:03d}",
                "title": f"{adj}{noun}{suffix}",
                "artist": artist,
                "genre": genre,
                "danceability": round(float(np.clip(np_rng.normal(d, sd), 0.0, 1.0)), 4),
                "energy": round(float(np.clip(np_rng.normal(e, se), 0.0, 1.0)), 4),
                "valence": round(float(np.clip(np_rng.normal(v, sv), 0.0, 1.0)), 4),
                "tempo": round(float(np.clip(np_rng.normal(t, st), 55.0, 195.0)), 2),
                "acousticness": round(float(np.clip(np_rng.normal(a, sa), 0.0, 1.0)), 4),
                "speechiness": round(float(np.clip(np_rng.normal(sp, ssp), 0.02, 0.90)), 4),
                "instrumentalness": round(float(np.clip(np_rng.normal(ins, sins), 0.0, 0.98)), 4),
                "loudness": round(float(np.clip(np_rng.normal(loud, sloud), -30.0, 0.0)), 2),
            })
            song_id += 1

    return pd.DataFrame(rows)


def build_listening_df(song_df: pd.DataFrame, n_users: int = 100, seed: int = 42) -> pd.DataFrame:
    """依使用者最愛曲風與次愛曲風加權抽樣，產生逼真的聆聽紀錄。"""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    genres = list(GENRE_PROFILES.keys())
    hot_song_ids = set(song_df.sample(12, random_state=7)["song_id"].tolist())
    records = []

    for u in range(n_users):
        user_id = f"user_{u:03d}"
        fav_genre = rng.choice(genres)
        second_genre = rng.choice([g for g in genres if g != fav_genre])

        n_songs = rng.randint(45, 110)
        weights = np.ones(len(song_df))
        weights[song_df["genre"].values == fav_genre] = 5.5
        weights[song_df["genre"].values == second_genre] = 2.2
        weights = weights / weights.sum()

        chosen_idx = np_rng.choice(len(song_df), size=n_songs, replace=False, p=weights)
        for i in chosen_idx:
            sid = song_df.iloc[i]["song_id"]
            play = int(np_rng.exponential(3.2) + 1)
            if sid in hot_song_ids:
                play += rng.randint(8, 45)
            records.append({
                "user_id": user_id,
                "song_id": sid,
                "play_count": min(play, 200),
            })

    return pd.DataFrame(records)


def seed_if_empty(target_engine=None, target_session_factory=None) -> bool:
    """若資料庫尚未有歌曲資料，自動建立資料表並批次寫入種子資料。"""
    eng = target_engine or engine
    sess_factory = target_session_factory or SessionLocal
    metadata.create_all(eng)

    with sess_factory() as db:
        count = db.execute(select(func.count()).select_from(songs_table)).scalar()
        if count and count > 0:
            return False

        song_df = build_song_df()
        listening_df = build_listening_df(song_df)

        song_rows = song_df[["song_id", "title", "artist", "genre"]].to_dict("records")
        feature_rows = song_df[[
            "song_id", "danceability", "energy", "valence", "tempo",
            "acousticness", "speechiness", "instrumentalness", "loudness",
        ]].to_dict("records")
        listening_rows = listening_df.to_dict("records")

        db.execute(songs_table.insert(), song_rows)
        db.execute(features_table.insert(), feature_rows)
        db.execute(listening_table.insert(), listening_rows)
        db.commit()

        print(f"[seed] 已建立 {len(song_rows)} 首歌曲與 {len(listening_rows)} 筆聆聽紀錄。")
        return True


if __name__ == "__main__":
    did_seed = seed_if_empty()
    print("Seeded." if did_seed else "資料已存在，略過重複補貨。")
