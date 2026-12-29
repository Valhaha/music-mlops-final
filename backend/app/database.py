# ============================================================
# database.py —— 資料庫連線引擎與工作階段（SQLAlchemy）
# ============================================================
# 生活比喻：
#   資料庫是一座倉庫，engine 是大門，Session 是每一次進出倉庫領貨的工作單。
#   只要改 .env 裡的 DATABASE_URL，就能從本機 SQLite 無痛切換到 Render PostgreSQL。
# ------------------------------------------------------------

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from .config import get_database_url

DATABASE_URL = get_database_url()

if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
    )
else:
    # Render PostgreSQL 雲端資料庫連線：
    # pool_pre_ping=True 會在每次借出連線前先輕敲一下確認還活著，
    # 避免雲端閒置斷線導致突然噴錯。
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_recycle=300,
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    """FastAPI 依賴注入函式：請求開始發工作單，結束必定歸還。"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
