# Chapter 7 雲端部署手把手指南（Render + Qdrant Cloud 免費方案）

本指南對應課本《手把手帶你實作完整機器學習專案》Chapter 7，協助你在約 15 分鐘內完成免費雲端部署。所有設定檔皆已幫你準備完成，完全不需要改動任何程式碼。

---

## 一、部署前檢查（免費不扣款確認）

| 服務 | 免費方案額度 | 注意事項 |
|---|---|---|
| **Render PostgreSQL** | Free 1GB 儲存空間 | 免費版建立後有效期限為 **30 天**（12 月底建立，1 月 5 日課堂驗收非常充裕）。 |
| **Render Web Service (FastAPI)** | Free 512MB RAM / 每月 750 小時 | 閒置 15 分鐘會自動休眠，展示前 **3 分鐘先點一次網址喚醒**即可；專案已附精簡 `backend/requirements-render.txt` 避免撐爆記憶體。 |
| **Qdrant Cloud** | Free Forever 1GB 叢集 | Free Tier（\$0/月）需先綁定信用卡做身分驗證，請確認選擇 Free 方案、勿透過 GCP Marketplace 訂閱，並於 1/5 驗收完成後刪除叢集與移除卡片；建立完成記得**立刻複製 API Key**（只顯示一次）。 |

---

## 二、步驟 1：推送專案至 GitHub

在專案資料夾（`D:\downloads\music-mlops-final`）開啟終端機：

### 情境 A：本機已完成 `git init` / `commit` / `remote add origin`，直接在網頁建好空 Repo `music-mlops-final` 後推送

```powershell
cd D:\downloads\music-mlops-final
git add CLOUD_DEPLOY_GUIDE.md ; git commit -m "docs: update GitHub username in deploy guide" ; git push -u origin main
```

### 情境 B：尚未在網頁建 Repo，使用 `gh` CLI 一鍵登入並建立推送

```powershell
cd D:\downloads\music-mlops-final
gh auth login
gh repo create Valhaha/music-mlops-final --public
git push -u origin main
```

> 若在全新資料夾從頭初始化，則依序執行：
> ```powershell
> git init
> git add .
> git commit -m "feat: music mlops final project (Ch7-Ch9)"
> git branch -M main
> git remote add origin https://github.com/Valhaha/music-mlops-final.git
> git push -u origin main
> ```
>
> `.gitignore` 已自動排除 `.env`、`mlflow_data/`、`qdrant_storage/` 與 `.venv/`，不會誤傳機密金鑰或大型暫存檔。

---

## 三、步驟 2：建立 Qdrant Cloud 免費叢集（課本 7.3.1）

1. 前往 https://cloud.qdrant.io/ 登入（可用 GitHub / Google 帳號）。
2. 點選 **Create Cluster** → 選擇 **Free** 方案（區域建議選 `Singapore` 或 `Tokyo`）。
3. 叢集啟動後，記下兩項資訊：
   - `QDRANT_URL`（例如 `https://xxxx.gcp.cloud.qdrant.io:6333`）
   - `QDRANT_API_KEY`（複製保存）

### 上傳音樂與使用者向量到 Qdrant Cloud（課本 7.3.2）

在本機終端機執行：

```powershell
uv run python scripts/upload_to_qdrant_cloud.py --url "你的_QDRANT_URL" --api-key "你的_QDRANT_API_KEY"
```

成功後會顯示：
- `song_features`：360 筆 8 維音訊特徵向量
- `user_song_vectors`：100 筆使用者聽歌品味向量
- 並自動跑一次餘弦相似度檢索驗證！

---

## 四、步驟 3：一鍵部署 Render PostgreSQL + FastAPI（課本 7.1 & 7.2）

本專案已內建 **`render.yaml` Blueprint**，不用手動慢慢填設定：

1. 前往 https://dashboard.render.com/ 並用 GitHub 登入。
2. 右上角點 **New +** → 選 **Blueprint** → 選擇你剛推上去的 `music-mlops-final` Repo。
3. Render 會自動辨識出兩個服務：
   - `music-postgres`（PostgreSQL 免費資料庫）
   - `music-fastapi-backend`（FastAPI 後端）
4. 當畫面要求填寫 `sync: false` 的環境變數時，填入剛才取得的：
   - `QDRANT_URL`
   - `QDRANT_API_KEY`
   - （`BENTOML_URL` 與 `MLFLOW_TRACKING_URI` 可先留空，展示時可指回本機或隧道網址）
5. 點擊 **Apply**，等待約 2~4 分鐘建置完成！

### （選用）手動驗證 / 搬遷資料至 Render PostgreSQL（課本 7.1.3 & 7.1.4）

FastAPI 啟動時其實已內建 `seed_if_empty()` 自動建表與補齊 360 首歌。若想親自示範課本的「本地搬遷到 Render PostgreSQL」腳本：

1. 在 Render 後台點進 `music-postgres` → 複製 **External Database URL**。
2. 執行搬遷與驗證腳本：
   ```powershell
   uv run python scripts/migrate_to_render_pg.py --db-url "你的_EXTERNAL_DATABASE_URL"
   ```
3. 也能直接把這組連線資訊填進 **DBeaver**（開啟 SSL mode: `require`）現場開給助教看 `songs`、`spotify_features`、`listening_history` 三張資料表！

---

## 五、步驟 4：驗收測試清單（課堂展示前確認）

1. 開啟 `https://<你的服務>.onrender.com/` → 看到 `"database_mode": "render_postgresql"`。
2. 開啟 `https://<你的服務>.onrender.com/cloud/status` → 確認 `database` 與 `qdrant` 皆為連線狀態且筆數正確。
3. 開啟 `https://<你的服務>.onrender.com/docs` → 測試 `/qdrant/similar/song_001` 與 `/qdrant/recommend/user_001`。
