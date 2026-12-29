# ============================================================
# frontend/app.py —— 智慧音樂搜尋、推薦與曲風分類 MLOps 展示介面
# ============================================================
# 完整保留期中 6 個推薦展示頁面，並新增期末三大章節助教檢視專頁：
#   - Ch7：Render PostgreSQL / FastAPI 與 Qdrant Cloud 向量檢索
#   - Ch8：MLflow Tracking 多模型比較、混淆矩陣與 Signature 攔截實測
#   - Ch9：BentoML 音樂曲風分類即時推論 API（含一鍵新歌上架寫入 DB + Qdrant）
# ------------------------------------------------------------

import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
MLFLOW_PUBLIC_URL = os.environ.get("MLFLOW_PUBLIC_URL", "http://127.0.0.1:5000")
BENTOML_PUBLIC_URL = os.environ.get("BENTOML_PUBLIC_URL", "http://127.0.0.1:3000")

st.set_page_config(
    page_title="智慧音樂 MLOps 期末專題",
    page_icon="🎵",
    layout="wide",
)


@st.cache_data(ttl=20)
def api_get(path: str, **params):
    try:
        r = requests.get(f"{API}{path}", params=params, timeout=12)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException as exc:
        st.error(f"連不到後端 API（{API}{path}）：{exc}")
        return None


def api_post(path: str, json_body: dict | None = None):
    try:
        r = requests.post(f"{API}{path}", json=json_body or {}, timeout=15)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException as exc:
        st.error(f"POST 請求失敗（{API}{path}）：{exc}")
        return None


# 側邊欄導覽
st.sidebar.title("🎵 智慧音樂 MLOps 系統")
st.sidebar.caption("期末專題 Demo｜C113151114 馬嘉駿")

section = st.sidebar.radio(
    "展示章節",
    [
        "☁️ Ch7｜雲端部署與 Qdrant 向量庫",
        "🧪 Ch8｜MLflow 追蹤與 Signature",
        "🍱 Ch9｜BentoML 曲風分類推論",
        "📊 系統總覽",
        "🔥 熱門榜",
        "🔍 音樂搜尋",
        "🎧 相似歌曲推薦",
        "👤 個人化推薦",
        "🕵️ 歌曲雷達圖",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**服務捷徑**\n"
    f"- [FastAPI Swagger]({API}/docs)\n"
    f"- [MLflow UI]({MLFLOW_PUBLIC_URL})\n"
    f"- [BentoML UI]({BENTOML_PUBLIC_URL})"
)
if st.sidebar.button("重新整理快取資料"):
    st.cache_data.clear()
    st.rerun()


# ============================================================
# Chapter 7：雲端環境狀態與 Qdrant 向量資料庫檢索
# ============================================================
if section == "☁️ Ch7｜雲端部署與 Qdrant 向量庫":
    st.title("☁️ Chapter 7｜Render 雲端環境與 Qdrant 向量資料庫")
    st.markdown(
        "展示後端服務對 **PostgreSQL（Render）**、**Qdrant 向量資料庫（Cloud / 本機持久化）**、"
        "**MLflow** 與 **BentoML** 四大服務的整合連線狀態，並實測向量近鄰檢索與推薦。"
    )

    status = api_get("/cloud/status")
    if status:
        c1, c2, c3, c4 = st.columns(4)
        db_mode = status["database"]["mode"]
        q_info = status["qdrant"]
        ml_info = status["mlflow"]
        bm_info = status["bentoml"]

        c1.metric("資料庫模式", db_mode)
        c2.metric("Qdrant 模式", q_info.get("mode", "offline"), "已連線" if q_info.get("connected") else "離線")
        c3.metric("MLflow 實驗", "已就緒" if ml_info.get("ready") else "未訓練")
        c4.metric("BentoML :3000", "上線中" if bm_info.get("online") else "未啟動（備援模式）")

        with st.expander("查看詳細連線與 Qdrant Collection 統計"):
            st.json(status)

        if q_info.get("collections"):
            col_a, col_b = st.columns(2)
            col_a.info(f"Qdrant `song_features` 向量筆數：**{q_info['collections'].get('song_features', 0)}** 筆（8 維餘弦距離）")
            col_b.info(f"Qdrant `user_song_vectors` 向量筆數：**{q_info['collections'].get('user_song_vectors', 0)}** 筆（品味向量）")

    st.divider()
    tab1, tab2 = st.tabs(["🎵 Qdrant 音訊向量找相似歌", "👥 Qdrant 品味向量找相似用戶推薦"])

    with tab1:
        st.subheader("從 Qdrant `song_features` 檢索最相似歌曲")
        songs = api_get("/songs") or []
        if songs:
            opts = {f"{s['title']} — {s['artist']} ({s['genre']})": s["song_id"] for s in songs}
            chosen = st.selectbox("選擇查詢基準歌", list(opts.keys()), key="qdrant_song_sel")
            k = st.slider("回傳幾首相似歌？", 3, 15, 8, key="qdrant_song_k")
            if st.button("執行 Qdrant 向量搜尋", key="btn_qdrant_song"):
                res = api_get(f"/qdrant/similar/{opts[chosen]}", limit=k)
                if res and res.get("results"):
                    df = pd.DataFrame(res["results"]).rename(columns={
                        "song_id": "編號",
                        "title": "歌名",
                        "artist": "歌手",
                        "genre": "曲風",
                        "qdrant_score": "Qdrant 餘弦相似度",
                    })
                    st.dataframe(df, use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("從 Qdrant `user_song_vectors` 找相似品味鄰居推薦歌曲")
        st.caption("對應課本 5.2.4 / 7.3：先到 Qdrant 找出聽歌品味最像的 5 位使用者，再回 PostgreSQL 撈出他們常聽而你沒聽過的歌。")
        users = api_get("/users") or []
        if users:
            uid = st.selectbox("選擇使用者", [u["user_id"] for u in users], key="qdrant_user_sel")
            k_u = st.slider("推薦幾首歌？", 5, 15, 10, key="qdrant_user_k")
            if st.button("執行 Qdrant 個人化推薦", key="btn_qdrant_user"):
                res = api_get(f"/qdrant/recommend/{uid}", limit=k_u)
                if res:
                    st.write("最相近品味的使用者（Top 5）：")
                    st.dataframe(
                        pd.DataFrame(res["similar_users"]).rename(columns={"user_id": "鄰居使用者", "similarity": "品味餘弦相似度"}),
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.write("為你精選的推薦歌曲：")
                    st.dataframe(
                        pd.DataFrame(res["recommendations"]).rename(columns={
                            "song_id": "編號",
                            "title": "歌名",
                            "artist": "歌手",
                            "genre": "曲風",
                            "qdrant_rec_score": "推薦分數",
                        }),
                        use_container_width=True,
                        hide_index=True,
                    )


# ============================================================
# Chapter 8：MLflow Tracking & MLflow Signature & Docker 說明
# ============================================================
elif section == "🧪 Ch8｜MLflow 追蹤與 Signature":
    st.title("🧪 Chapter 8｜MLflow Tracking、Model Signature 與 Docker")
    st.markdown(
        "使用 **MLflow Tracking** 追蹤比較 3 種音樂曲風分類模型，定義 **Model Signature & Input Example**，"
        "並將最佳模型註冊至 **Model Registry（`@champion`）**。同時提供 Docker Compose 部署架構（MLflow + PostgreSQL + MinIO）。"
    )

    summary = api_get("/mlflow/summary")
    if not summary or not summary.get("ready"):
        st.warning(summary.get("message", "請先執行 Chapter 8 訓練腳本。") if summary else "無法讀取 MLflow 摘要。")
    else:
        cm = summary["champion_metrics"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("冠軍模型 (@champion)", summary["champion_run_name"])
        m2.metric("註冊版本", f"{summary['registered_model_name']} v{summary['champion_version']}")
        m3.metric("測試集準確率", f"{cm['test_accuracy'] * 100:.2f}%")
        m4.metric("Macro F1-score", f"{cm['test_f1_macro']:.4f}")

        st.subheader("1. 三組分類模型實驗比較（MLflow Tracking）")
        run_rows = []
        for r in summary["runs"]:
            run_rows.append({
                "實驗名稱 (Run)": r["run_name"],
                "模型類型": r["model_type"],
                "Train Accuracy": r["metrics"]["train_accuracy"],
                "Test Accuracy": r["metrics"]["test_accuracy"],
                "Test Macro F1": r["metrics"]["test_f1_macro"],
                "5-Fold CV F1": r["metrics"]["cv_5fold_f1_mean"],
                "Run ID": r["run_id"][:10] + "...",
            })
        df_runs = pd.DataFrame(run_rows)
        st.dataframe(df_runs, use_container_width=True, hide_index=True)

        col_l, col_r = st.columns([1.2, 1.0])
        with col_l:
            df_plot = df_runs.melt(
                id_vars=["實驗名稱 (Run)"],
                value_vars=["Test Accuracy", "Test Macro F1", "5-Fold CV F1"],
                var_name="評估指標",
                value_name="分數",
            )
            fig = px.bar(
                df_plot,
                x="實驗名稱 (Run)",
                y="分數",
                color="評估指標",
                barmode="group",
                range_y=[0.7, 1.02],
                title="各分類模型評估指標比較",
            )
            st.plotly_chart(fig, use_container_width=True)
        with col_r:
            st.write("**冠軍模型混淆矩陣（Confusion Matrix）**")
            st.image(f"{API}/mlflow/confusion-matrix", use_container_width=True)

        st.subheader("2. Model Signature 規格與防呆攔截實測")
        sig_c1, sig_c2 = st.columns(2)
        with sig_c1:
            st.markdown("**輸入規格 (Inputs Schema)**")
            st.code(summary.get("signature_inputs", ""), language="text")
        with sig_c2:
            st.markdown("**輸出規格 (Outputs Schema)**")
            st.code(summary.get("signature_outputs", ""), language="text")

        if st.button("🛡️ 一鍵實測：正確輸入 vs 錯誤欄位觸發 Signature 攔截"):
            with st.spinner("正在載入 MLflow @champion 模型並進行 Schema 測試..."):
                v = api_post("/mlflow/verify-signature")
            if v and v.get("ok"):
                ok_c, bad_c = st.columns(2)
                with ok_c:
                    st.success(f"合法輸入測試通過！預測曲風：**{v['valid_test']['prediction']}**")
                    st.json(v["valid_test"]["sample_input"])
                with bad_c:
                    if v["invalid_test"]["blocked_by_signature"]:
                        st.error("非法輸入已遭 MLflow Signature 成功攔截！")
                    st.json(v["invalid_test"]["sample_input"])
                    st.code(v["invalid_test"]["error_message"], language="text")
            else:
                st.error(f"驗證失敗：{v}")

        st.subheader("3. Docker Compose 容器化部署架構（課本 Chapter 8.4）")
        st.info(
            "專案已附完整容器編排檔：`docker/mlflow-stack/docker-compose.yml`（MLflow + PostgreSQL 16 + MinIO S3 物件儲存）"
            "以及根目錄 `docker-compose.yml`（整合 db / qdrant / mlflow / bentoml / api / web 六大服務）。"
            "於已安裝 Docker Desktop 的電腦執行 `docker compose up --build` 即可一鍵啟動。"
        )


# ============================================================
# Chapter 9：BentoML 音樂曲風分類推論服務
# ============================================================
elif section == "🍱 Ch9｜BentoML 曲風分類推論":
    st.title("🍱 Chapter 9｜BentoML 音樂曲風分類即時推論 API")
    st.markdown(
        "從 MLflow Registry 下載 `@champion` 模型並透過 `bentoml.mlflow.import_model` 匯入 BentoML，"
        "封裝成獨立 REST API 服務（`:3000/predict`）。調整下方音訊特徵滑桿即可即時預測曲風！"
    )

    # 一鍵帶入各曲風範例值，方便課堂向助教快速 Demo
    presets = {
        "電子音樂範例": dict(danceability=0.84, energy=0.91, valence=0.58, tempo=130.0, acousticness=0.05, speechiness=0.08, instrumentalness=0.48, loudness=-4.5),
        "搖滾範例":     dict(danceability=0.50, energy=0.88, valence=0.48, tempo=124.0, acousticness=0.12, speechiness=0.06, instrumentalness=0.15, loudness=-5.0),
        "嘻哈範例":     dict(danceability=0.83, energy=0.70, valence=0.56, tempo=94.0,  acousticness=0.18, speechiness=0.31, instrumentalness=0.02, loudness=-6.2),
        "流行範例":     dict(danceability=0.75, energy=0.74, valence=0.74, tempo=114.0, acousticness=0.25, speechiness=0.09, instrumentalness=0.02, loudness=-5.8),
        "爵士範例":     dict(danceability=0.44, energy=0.33, valence=0.57, tempo=84.0,  acousticness=0.80, speechiness=0.05, instrumentalness=0.56, loudness=-14.5),
        "民謠範例":     dict(danceability=0.48, energy=0.39, valence=0.55, tempo=98.0,  acousticness=0.85, speechiness=0.04, instrumentalness=0.12, loudness=-12.2),
    }

    st.write("**快速帶入曲風範例：**")
    p_cols = st.columns(len(presets))
    for i, (label, vals) in enumerate(presets.items()):
        if p_cols[i].button(label, use_container_width=True):
            for k, v in vals.items():
                st.session_state[f"feat_{k}"] = v

    defaults = presets["電子音樂範例"]
    with st.form("bentoml_predict_form"):
        c1, c2 = st.columns(2)
        with c1:
            danceability = st.slider("💃 danceability（舞曲感）", 0.0, 1.0, float(st.session_state.get("feat_danceability", defaults["danceability"])), 0.01)
            energy = st.slider("⚡ energy（能量感）", 0.0, 1.0, float(st.session_state.get("feat_energy", defaults["energy"])), 0.01)
            valence = st.slider("😊 valence（正向情緒）", 0.0, 1.0, float(st.session_state.get("feat_valence", defaults["valence"])), 0.01)
            tempo = st.slider("🥁 tempo（BPM）", 55.0, 195.0, float(st.session_state.get("feat_tempo", defaults["tempo"])), 1.0)
        with c2:
            acousticness = st.slider("🎸 acousticness（原聲感）", 0.0, 1.0, float(st.session_state.get("feat_acousticness", defaults["acousticness"])), 0.01)
            speechiness = st.slider("🎤 speechiness（說唱比例）", 0.0, 1.0, float(st.session_state.get("feat_speechiness", defaults["speechiness"])), 0.01)
            instrumentalness = st.slider("🎹 instrumentalness（純樂器感）", 0.0, 1.0, float(st.session_state.get("feat_instrumentalness", defaults["instrumentalness"])), 0.01)
            loudness = st.slider("🔊 loudness（響度 dB）", -30.0, 0.0, float(st.session_state.get("feat_loudness", defaults["loudness"])), 0.5)

        st.markdown("---")
        s1, s2, s3 = st.columns([1.2, 1.2, 1.0])
        title = s1.text_input("新歌名稱（選填，勾選上架時寫入資料庫）", placeholder="例如：Midnight Synth")
        artist = s2.text_input("歌手名稱（選填）", placeholder="例如：AI DJ")
        save_to_db = s3.checkbox("同步上架並寫入 Qdrant", value=False)

        submitted = st.form_submit_button("🚀 送往 BentoML 預測曲風", use_container_width=True)

    if submitted:
        payload = {
            "danceability": danceability,
            "energy": energy,
            "valence": valence,
            "tempo": tempo,
            "acousticness": acousticness,
            "speechiness": speechiness,
            "instrumentalness": instrumentalness,
            "loudness": loudness,
            "title": title or None,
            "artist": artist or None,
            "save_to_db": save_to_db,
        }
        res = api_post("/classify", json_body=payload)
        if res:
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("預測曲風", res["predicted_genre"])
            r2.metric("信心度", f"{res['confidence'] * 100:.2f}%")
            r3.metric("推論延遲", f"{res['latency_ms']:.1f} ms")
            r4.metric("推論來源", res["model_source"])

            if res.get("model_tag"):
                st.caption(f"使用模型標籤：`{res['model_tag']}`")
            if res.get("saved_song_id"):
                st.success(f"新歌已寫入資料庫與 Qdrant 向量庫！歌曲編號：`{res['saved_song_id']}`")
                st.cache_data.clear()

            probs = res.get("probabilities", {})
            if probs:
                df_prob = pd.DataFrame([{"曲風": g, "機率": p} for g, p in probs.items()])
                fig = px.bar(
                    df_prob,
                    x="機率",
                    y="曲風",
                    orientation="h",
                    color="機率",
                    range_x=[0, 1],
                    color_continuous_scale="Teal",
                    title="6 大曲風預測機率分布（BentoML 回傳）",
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig, use_container_width=True)


# ============================================================
# 基礎功能（保留期中 6 頁並擴充為 8 項特徵與 360 首歌）
# ============================================================
elif section == "📊 系統總覽":
    st.title("📊 系統總覽")
    stats = api_get("/stats")
    if stats:
        c1, c2, c3 = st.columns(3)
        c1.metric("歌曲總數", stats.get("songs"))
        c2.metric("使用者總數", stats.get("users"))
        c3.metric("聆聽紀錄筆數", f"{stats.get('listens'):,}")

        genres = stats.get("genres", [])
        if genres:
            dfg = pd.DataFrame(genres)
            st.plotly_chart(px.pie(dfg, names="genre", values="cnt", hole=0.4, title="各曲風歌曲數量分布"), use_container_width=True)

        pop = api_get("/popular", limit=10)
        if pop:
            dfp = pd.DataFrame(pop).sort_values("plays")
            st.plotly_chart(px.bar(dfp, x="plays", y="title", color="genre", orientation="h", title="播放次數前 10 名"), use_container_width=True)


elif section == "🔥 熱門榜":
    st.title("🔥 熱門歌曲排行榜")
    n = st.slider("顯示前幾名？", 5, 25, 10)
    pop = api_get("/popular", limit=n)
    if pop:
        df = pd.DataFrame(pop)
        df["排名"] = range(1, len(df) + 1)
        df = df.rename(columns={"title": "歌名", "artist": "歌手", "genre": "曲風", "plays": "播放次數"})
        st.dataframe(df[["排名", "歌名", "歌手", "曲風", "播放次數"]], use_container_width=True, hide_index=True)
        st.plotly_chart(px.bar(df, x="播放次數", y="歌名", color="曲風", orientation="h", title="熱門歌曲播放次數"), use_container_width=True)


elif section == "🔍 音樂搜尋":
    st.title("🔍 音樂搜尋")
    q = st.text_input("輸入歌名、歌手或曲風（例如：霓虹、爵士、Mia）")
    if q:
        songs = api_get("/search", q=q, limit=30)
        if songs:
            df = pd.DataFrame(songs).rename(columns={"song_id": "編號", "title": "歌名", "artist": "歌手", "genre": "曲風"})
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("找不到符合的歌曲。")


elif section == "🎧 相似歌曲推薦":
    st.title("🎧 相似歌曲推薦")
    songs = api_get("/songs") or []
    if songs:
        opts = {f"{s['title']} — {s['artist']} ({s['genre']})": s["song_id"] for s in songs}
        label = st.selectbox("選擇一首歌", list(opts.keys()))
        method = st.radio("推薦方法", ["混合 (hybrid)", "內容式 (聽起來像)", "協同過濾 (大家常一起聽)"], horizontal=True)
        m_key = {"混合 (hybrid)": "hybrid", "內容式 (聽起來像)": "content", "協同過濾 (大家常一起聽)": "collaborative"}[method]
        if st.button("開始推薦"):
            recs = api_get(f"/recommend/similar/{opts[label]}", method=m_key, limit=10)
            if recs:
                df = pd.DataFrame(recs).rename(columns={
                    "song_id": "編號", "title": "歌名", "artist": "歌手", "genre": "曲風",
                    "similarity": "相似度", "score": "分數",
                })
                cols = [c for c in ["編號", "歌名", "歌手", "曲風", "相似度", "分數"] if c in df.columns]
                st.dataframe(df[cols], use_container_width=True, hide_index=True)


elif section == "👤 個人化推薦":
    st.title("👤 個人化推薦（協同過濾）")
    users = api_get("/users") or []
    if users:
        uid = st.selectbox("選擇使用者", [u["user_id"] for u in users])
        n = st.slider("推薦幾首？", 5, 20, 10)
        if st.button("幫他推薦"):
            recs = api_get(f"/recommend/user/{uid}", limit=n)
            if recs:
                df = pd.DataFrame(recs).rename(columns={
                    "song_id": "編號", "title": "歌名", "artist": "歌手", "genre": "曲風", "score": "推薦分數",
                })
                st.dataframe(df[["編號", "歌名", "歌手", "曲風", "推薦分數"]], use_container_width=True, hide_index=True)
                st.plotly_chart(px.bar(df, x="推薦分數", y="歌名", color="曲風", orientation="h", title=f"給 {uid} 的推薦"), use_container_width=True)


elif section == "🕵️ 歌曲雷達圖":
    st.title("🕵️ 歌曲音訊特徵雷達圖（8 維特徵）")
    songs = api_get("/songs") or []
    if songs:
        opts = {f"{s['title']} — {s['artist']} ({s['genre']})": s["song_id"] for s in songs}
        selected = st.multiselect("選擇要比較的歌曲（最多 3 首）", list(opts.keys()), max_selections=3)
        if selected:
            dims = ["danceability", "energy", "valence", "tempo", "acousticness", "speechiness", "instrumentalness", "loudness"]
            fig = go.Figure()
            rows = []
            for label in selected:
                d = api_get(f"/song/{opts[label]}")
                if d:
                    vals = [
                        d["danceability"],
                        d["energy"],
                        d["valence"],
                        min(max((d["tempo"] - 50) / 150.0, 0.0), 1.0),
                        d["acousticness"],
                        d["speechiness"],
                        d["instrumentalness"],
                        min(max((d["loudness"] + 30.0) / 30.0, 0.0), 1.0),
                    ]
                    fig.add_trace(go.Scatterpolar(r=vals, theta=dims, fill="toself", name=label))
                    rows.append({
                        "歌名": d["title"],
                        "曲風": d["genre"],
                        "舞曲感": round(d["danceability"], 2),
                        "能量": round(d["energy"], 2),
                        "情緒": round(d["valence"], 2),
                        "BPM": round(d["tempo"], 1),
                        "原聲感": round(d["acousticness"], 2),
                        "說唱": round(d["speechiness"], 2),
                        "純樂器": round(d["instrumentalness"], 2),
                        "響度(dB)": round(d["loudness"], 1),
                    })
            fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), height=500)
            st.plotly_chart(fig, use_container_width=True)
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
