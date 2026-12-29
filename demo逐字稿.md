# 期末專題 Demo 逐字稿（4 分鐘助教檢視版）

> 使用方式：**「動作」** 括號不要念，其餘照念。整段約 3 分半至 4 分鐘，精準對齊助教三大檢視點。

---

## 開場（畫面停在 Streamlit「☁️ Ch7｜雲端部署與 Qdrant 向量庫」）

**動作**：打招呼，確認四個服務（`8501` / `8000` / `5000` / `3000`）都開在瀏覽器分頁上。

> 助教好，這是我的期末專題：智慧音樂搜尋、推薦與曲風分類 MLOps 系統。
> 我延續期中的音樂推薦系統，把課本 Chapter 7、8、9 的雲端部署、MLflow、Docker 和 BentoML 全部整合進來，以下依序展示。

---

## 檢視點 1｜Chapter 7：Render PostgreSQL + FastAPI + Qdrant Cloud

**動作**：指著四張狀態卡 → 點開「查看詳細連線」→ 切「Qdrant 音訊向量找相似歌」按搜尋 → 再切「Qdrant 品味向量找相似用戶推薦」按推薦。

> 第一部分是 Chapter 7。
> 我把原本期中資料擴充成 6 種曲風共 360 首歌、8 個音訊特徵和 100 位使用者。
> 雲端部署我寫好了 `render.yaml` Blueprint，一鍵就能建立 Render PostgreSQL 和 FastAPI；程式裡也做了網址相容轉換，把 `postgres://` 自動轉成 `postgresql+psycopg://`。
> 向量資料庫則是串接 Qdrant，目前有 `song_features` 和 `user_song_vectors` 兩個 Collection，支援 Qdrant Cloud 金鑰切換；現場可以看到輸入一首歌就能做餘弦近鄰搜尋，也能先在 Qdrant 找品味最像的使用者，再回資料庫推薦他沒聽過的歌。

---

## 檢視點 2｜Chapter 8：MLflow Tracking & Signature + Docker

**動作**：切到「🧪 Ch8｜MLflow 追蹤與 Signature」→ 指比較表與混淆矩陣 → 按下「一鍵實測：正確輸入 vs 錯誤欄位觸發 Signature 攔截」→ 切換瀏覽器分頁秀一下 MLflow UI (`:5000`) 與 VS Code 裡的 `docker/mlflow-stack/docker-compose.yml`。

> 第二部分是 Chapter 8。
> 我用 MLflow Tracking 同時訓練並比較三種音樂曲風分類模型：Logistic Regression、Random Forest 跟 Gradient Boosting，記錄所有參數、評估指標、5-Fold 交叉驗證和混淆矩陣。
> 表現最好的模型已經自動註冊到 Model Registry，加上 Tags 跟 `@champion` 別名。
> 重點是 MLflow Signature，我現場按這個測試按鈕：正常 8 個欄位的資料會順利預測出曲風；但如果故意塞錯誤欄位進來，Signature 就會當場攔截並丟出 Schema 錯誤。
> Docker 部署部分，我在 `docker/mlflow-stack/docker-compose.yml` 寫好了課本 8.4 的完整架構，用容器串起 MLflow Server、PostgreSQL 跟 MinIO 物件儲存，根目錄也有六服務一鍵編排檔。

---

## 檢視點 3｜Chapter 9：BentoML 模型部署與即時推論

**動作**：切到「🍱 Ch9｜BentoML 曲風分類推論」→ 點「爵士範例」→ 按「送往 BentoML 預測曲風」→ 再點「電子音樂範例」預測一次 →（選填）勾選同步上架寫入資料庫。

> 最後是 Chapter 9，BentoML 模型部署。
> 我先從 MLflow Registry 下載剛剛的 `@champion` 模型，再用 `bentoml.mlflow.import_model` 匯入 BentoML Model Store，最後用 `@bentoml.service` 包成開在 3000 port 的獨立推論 API。
> 這裡點「爵士範例」送給 BentoML 推論，它會即時回傳預測曲風、6 大曲風的信心機率分布跟推論延遲毫秒數；換成「電子音樂範例」也能馬上分辨出來，甚至可以把新歌連同預測曲風直接寫回資料庫跟 Qdrant 向量庫。

---

## 結尾

> 以上就是 Chapter 7、8、9 的完整展示，另外工作日誌與部署手冊也都整理好了，謝謝助教。
