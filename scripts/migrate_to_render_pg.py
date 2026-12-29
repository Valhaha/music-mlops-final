# ============================================================
# migrate_to_render_pg.py —— Chapter 7.1.3 資料搬遷腳本
# ============================================================
# 用途：一鍵建立資料表並將 360 首歌曲、特徵與聆聽紀錄寫入 Render PostgreSQL，
#       最後查詢筆數進行驗證（對應課本 7.1.3 與 7.1.4）。
#
# 執行方式：
#   uv run python scripts/migrate_to_render_pg.py --db-url "postgresql://..."
#   （或先在 .env 設定 DATABASE_URL，再直接執行不帶參數）
# ------------------------------------------------------------

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from backend.app.config import get_database_url, normalize_database_url
from backend.app.seed import (
    features_table,
    listening_table,
    seed_if_empty,
    songs_table,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="將音樂種子資料搬遷至 Render PostgreSQL")
    parser.add_argument("--db-url", type=str, default=None, help="Render PostgreSQL External Database URL")
    args = parser.parse_args()

    raw_url = args.db_url or get_database_url()
    db_url = normalize_database_url(raw_url)
    print(f"[Migrate] 目標資料庫：{db_url.split('@')[-1] if '@' in db_url else db_url}")

    engine = create_engine(db_url, pool_pre_ping=True)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    did_seed = seed_if_empty(target_engine=engine, target_session_factory=Session)
    print("[Migrate] 寫入狀態：", "已成功搬遷寫入！" if did_seed else "資料表已有資料，略過重複寫入。")

    with Session() as db:
        n_songs = db.execute(select(func.count()).select_from(songs_table)).scalar()
        n_feats = db.execute(select(func.count()).select_from(features_table)).scalar()
        n_listens = db.execute(select(func.count()).select_from(listening_table)).scalar()
    print(f"[Verify] songs={n_songs} 筆 | spotify_features={n_feats} 筆 | listening_history={n_listens} 筆")


if __name__ == "__main__":
    main()
