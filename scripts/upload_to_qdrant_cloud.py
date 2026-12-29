# ============================================================
# upload_to_qdrant_cloud.py —— Chapter 7.3.2 向量資料上傳腳本
# ============================================================
# 用途：將歌曲特徵向量（song_features）與使用者品味向量（user_song_vectors）
#       批次上傳至 Qdrant Cloud 免費叢集，並執行一次餘弦檢索驗證。
#
# 執行方式：
#   uv run python scripts/upload_to_qdrant_cloud.py --url "https://xxx.cloud.qdrant.io:6333" --api-key "YOUR_KEY"
#   （或先在 .env 設定 QDRANT_URL / QDRANT_API_KEY）
# ------------------------------------------------------------

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from qdrant_client import QdrantClient

from backend.app.database import SessionLocal
from backend.app.seed import seed_if_empty
from backend.app.vector_store import (
    QDRANT_COLLECTION_SONGS,
    QDRANT_COLLECTION_USERS,
    sync_all_vectors_from_db,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="批次上傳音樂與使用者向量至 Qdrant Cloud")
    parser.add_argument("--url", type=str, default=os.environ.get("QDRANT_URL", ""), help="Qdrant Cloud Cluster URL")
    parser.add_argument("--api-key", type=str, default=os.environ.get("QDRANT_API_KEY", ""), help="Qdrant Cloud API Key")
    parser.add_argument("--force", action="store_true", help="強制重新覆寫所有向量")
    args = parser.parse_args()

    if not args.url:
        print("[ERROR] 請提供 --url 或先在 .env 設定 QDRANT_URL。")
        sys.exit(1)

    seed_if_empty()
    qc = QdrantClient(url=args.url, api_key=args.api_key or None, timeout=25)
    print(f"[Qdrant Cloud] 已連線：{args.url}")

    with SessionLocal() as db:
        result = sync_all_vectors_from_db(db, client=qc, force=args.force or True)

    songs_cnt = qc.count(QDRANT_COLLECTION_SONGS, exact=True).count
    users_cnt = qc.count(QDRANT_COLLECTION_USERS, exact=True).count
    print(f"[DONE] 上傳完成：songs_upserted={result['songs_upserted']} (總數 {songs_cnt})")
    print(f"                 users_upserted={result['users_upserted']} (總數 {users_cnt})")

    # 檢索驗證
    sample = qc.scroll(QDRANT_COLLECTION_SONGS, limit=1, with_vectors=True, with_payload=True)[0]
    if sample:
        hits = qc.query_points(
            collection_name=QDRANT_COLLECTION_SONGS,
            query=sample[0].vector,
            limit=4,
            with_payload=True,
        ).points
        print("\n[Verify] 以第一首歌執行 Qdrant Cloud 餘弦近鄰檢索 Top 3：")
        for pt in hits[1:]:
            p = pt.payload or {}
            print(f"  - {p.get('title')} ({p.get('genre')}) | score={pt.score:.4f}")


if __name__ == "__main__":
    main()
