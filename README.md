# 智慧音樂搜尋、推薦與曲風分類 MLOps 系統（期末專題）

延續期中專題「音樂搜尋與推薦系統」，對應教材《手把手帶你實作完整機器學習專案》（深智 DM2586）完成 **Chapter 7、Chapter 8、Chapter 9** 全端與 MLOps 升級版。

- **學生**：C113151114 馬嘉駿
- **驗收日期**：116 年 1 月 5 日第 5~7 節

## 一、期末三大展示主題對照表

| 章節 | 助教檢視重點 | 本專案實作檔案與驗證方式 |
|---|---|---|
| **Chapter 7** | Render 部署 PostgreSQL 與 FastAPI；設定 Qdrant Cloud | `render.yaml`、`backend/app/config.py`、`backend/app/vector_store.py`、`scripts/migrate_to_render_pg.py`、`scripts/upload_to_qdrant_cloud.py`、`CLOUD_DEPLOY_GUIDE.md` |
| **Chapter 8** | MLflow Tracking & MLflow Signature 建立音樂分類模型；使用 Docker 部署 | `mlops/train_genre_classifier.py`、`mlops/verify_signature.py`、`docker/mlflow-stack/docker-compose.yml`（MLflow + PostgreSQL + MinIO）、根目錄 `docker-compose.yml` |
| **Chapter 9** | 將 Chapter 8 完成的模型部署到 BentoML | `mlops/export_to_bentoml.py`、`bentoml_service/service.py`、`bentoml_service/bentofile.yaml`、`bentoml_service/Dockerfile` |

## 二、系統架構圖

```text
Streamlit 前端 (:8501)
   ├── Ch7 頁面 ──> FastAPI (:8000) ──> PostgreSQL (Render / 本機 SQLite)
   │                               └──> Qdrant (Qdrant Cloud / 本機持久化)
   ├── Ch8 頁面 ──> MLflow Tracking Server (:5000) + Model Registry (@champion)
   │                (Docker Compose: MLflow + PostgreSQL + MinIO)
   └── Ch9 頁面 ──> FastAPI /classify ──> BentoML Model Server (:3000/predict)
```

## 三、一鍵啟動方式（Windows 免裝 Docker 版）

1. **第一次使用**：雙擊 `install.bat`（會自動用 `uv` 建立 Python 3.11 環境、訓練 3 組 MLflow 分類模型、驗證 Signature，並匯出冠軍模型至 BentoML）。
2. **展示當天**：雙擊 `run_all.bat`，會自動啟動四個服務：
   - Streamlit 展示介面：`http://127.0.0.1:8501`
   - FastAPI Swagger 文件：`http://127.0.0.1:8000/docs`
   - MLflow 實驗追蹤後台：`http://127.0.0.1:5000`
   - BentoML 模型推論服務：`http://127.0.0.1:3000`

## 四、Docker 部署方式（已裝 Docker Desktop 的電腦）

- **全系統一鍵啟動（6 個容器）**：
  ```bash
  docker compose up --build -d
  ```
- **課本 Ch8.4 獨立 MLflow 堆疊（MLflow + PostgreSQL + MinIO）**：
  ```bash
  cd docker/mlflow-stack
  docker compose up --build -d
  ```

## 五、雲端部署（Render + Qdrant Cloud）

請見 [CLOUD_DEPLOY_GUIDE.md](CLOUD_DEPLOY_GUIDE.md)，約 15 分鐘即可完成免費雲端部署並切換 `.env` 連線。
