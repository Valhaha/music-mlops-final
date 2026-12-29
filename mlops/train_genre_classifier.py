# ============================================================
# train_genre_classifier.py —— Chapter 8 核心訓練腳本
# ============================================================
# 對應課本《手把手帶你實作完整機器學習專案》Chapter 8：
#   8.2 MLflow Tracking：同時訓練並追蹤 3 種音樂曲風分類模型，比較指標
#   8.3 MLflow Signature & Input Example：明確定義輸入/輸出 Schema 契約
#   8.5 MLflow Model Registry：選出最佳模型註冊，加上 Tags 與 @champion Alias
#
# 執行方式：
#   uv run python -m mlops.train_genre_classifier
# ------------------------------------------------------------

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.app.config import (
    FEATURE_COLS,
    MLFLOW_CHAMPION_ALIAS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_REGISTERED_MODEL_NAME,
    MLOPS_CONFUSION_MATRIX_PATH,
    MLOPS_SUMMARY_PATH,
    get_mlflow_artifact_root,
    get_mlflow_tracking_uri,
)
from backend.app.seed import build_song_df

# Windows 中文字型設定（確保混淆矩陣圖表的曲風標籤不會變方塊）
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    title: str,
    output_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, shrink=0.85)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="真實曲風 (Actual)",
        xlabel="預測曲風 (Predicted)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def ensure_experiment(client: MlflowClient, name: str, artifact_root: str) -> str:
    exp = client.get_experiment_by_name(name)
    if exp is None:
        return client.create_experiment(name=name, artifact_location=artifact_root)
    return exp.experiment_id


def train_and_track() -> dict:
    tracking_uri = get_mlflow_tracking_uri()
    artifact_root = get_mlflow_artifact_root()
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    exp_id = ensure_experiment(client, MLFLOW_EXPERIMENT_NAME, artifact_root)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    print(f"[MLflow] Tracking URI : {tracking_uri}")
    print(f"[MLflow] Experiment   : {MLFLOW_EXPERIMENT_NAME} (id={exp_id})")

    # 1. 準備 360 首歌曲與 8 項標準音訊特徵
    df = build_song_df(songs_per_genre=60, seed=42)
    X_df = df[FEATURE_COLS].astype("float64")
    y = df["genre"].astype(str)
    labels = sorted(y.unique().tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"[Data] 總筆數={len(df)} | 訓練集={len(X_train)} | 測試集={len(X_test)} | 曲風類別={labels}")

    # 2. 定義 3 組候選分類模型（全部包進 Pipeline，確保推論時前處理標準化一致）
    candidates = [
        (
            "LogisticRegression_Pipeline",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=800, C=1.0, random_state=42)),
            ]),
            {"model_type": "LogisticRegression", "C": 1.0, "max_iter": 800, "scaler": "StandardScaler"},
        ),
        (
            "RandomForest_Classifier",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)),
            ]),
            {"model_type": "RandomForestClassifier", "n_estimators": 150, "max_depth": 8, "scaler": "StandardScaler"},
        ),
        (
            "GradientBoosting_Classifier",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42)),
            ]),
            {"model_type": "GradientBoostingClassifier", "n_estimators": 100, "learning_rate": 0.08, "max_depth": 3},
        ),
    ]

    tmp_dir = PROJECT_ROOT / "mlops" / "_tmp_artifacts"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    input_example = X_train.head(5)

    run_summaries = []
    best_entry = None

    for run_name, pipeline, params in candidates:
        print(f"\n--- 訓練模型：{run_name} ---")
        with mlflow.start_run(run_name=run_name) as run:
            cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")
            pipeline.fit(X_train, y_train)

            train_preds = pipeline.predict(X_train)
            test_preds = pipeline.predict(X_test)

            metrics = {
                "train_accuracy": round(float(accuracy_score(y_train, train_preds)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
                "test_f1_macro": round(float(f1_score(y_test, test_preds, average="macro")), 4),
                "test_precision_macro": round(float(precision_score(y_test, test_preds, average="macro")), 4),
                "test_recall_macro": round(float(recall_score(y_test, test_preds, average="macro")), 4),
                "cv_5fold_f1_mean": round(float(cv_scores.mean()), 4),
                "cv_5fold_f1_std": round(float(cv_scores.std()), 4),
            }

            mlflow.log_params({
                **params,
                "n_features": len(FEATURE_COLS),
                "features": ",".join(FEATURE_COLS),
                "train_size": len(X_train),
                "test_size": len(X_test),
                "n_classes": len(labels),
            })
            mlflow.log_metrics(metrics)
            mlflow.set_tags({"chapter": "chapter_8", "task": "music_genre_classification"})

            # 產出並記錄混淆矩陣圖 & 分類報告
            cm_path = tmp_dir / f"cm_{run_name}.png"
            save_confusion_matrix_plot(
                y_test.to_numpy(),
                test_preds,
                labels,
                title=f"{run_name} 混淆矩陣 (F1={metrics['test_f1_macro']:.3f})",
                output_path=cm_path,
            )
            mlflow.log_artifact(str(cm_path), artifact_path="evaluation")

            report_txt = classification_report(y_test, test_preds, digits=4)
            report_path = tmp_dir / f"report_{run_name}.txt"
            report_path.write_text(report_txt, encoding="utf-8")
            mlflow.log_artifact(str(report_path), artifact_path="evaluation")

            # 建立 MLflow Model Signature 與 Input Example（課本 8.3 重點）
            signature = infer_signature(X_train, train_preds)
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="genre_classifier",
                signature=signature,
                input_example=input_example,
            )

            print(
                f"  Run ID={run.info.run_id[:8]}... | "
                f"Test Acc={metrics['test_accuracy']:.4f} | "
                f"Test F1={metrics['test_f1_macro']:.4f} | "
                f"CV5 F1={metrics['cv_5fold_f1_mean']:.4f}"
            )

            entry = {
                "run_id": run.info.run_id,
                "run_name": run_name,
                "model_type": params["model_type"],
                "params": params,
                "metrics": metrics,
                "signature_inputs": str(signature.inputs),
                "signature_outputs": str(signature.outputs),
                "cm_path": cm_path,
            }
            run_summaries.append(entry)

            if best_entry is None or (
                metrics["test_f1_macro"], metrics["cv_5fold_f1_mean"]
            ) > (
                best_entry["metrics"]["test_f1_macro"], best_entry["metrics"]["cv_5fold_f1_mean"]
            ):
                best_entry = entry

    # 3. 註冊最佳模型至 MLflow Model Registry，並設定 Tags 與 @champion Alias（課本 8.5）
    assert best_entry is not None
    champion_model_uri = f"runs:/{best_entry['run_id']}/genre_classifier"
    mv = mlflow.register_model(
        model_uri=champion_model_uri,
        name=MLFLOW_REGISTERED_MODEL_NAME,
    )

    client.set_registered_model_tag(MLFLOW_REGISTERED_MODEL_NAME, "task", "music_genre_classification")
    client.set_registered_model_tag(MLFLOW_REGISTERED_MODEL_NAME, "chapter", "chapter_8")
    client.set_model_version_tag(
        name=MLFLOW_REGISTERED_MODEL_NAME,
        version=mv.version,
        key="best_run_name",
        value=best_entry["run_name"],
    )
    client.set_model_version_tag(
        name=MLFLOW_REGISTERED_MODEL_NAME,
        version=mv.version,
        key="test_f1_macro",
        value=str(best_entry["metrics"]["test_f1_macro"]),
    )
    client.set_registered_model_alias(
        name=MLFLOW_REGISTERED_MODEL_NAME,
        alias=MLFLOW_CHAMPION_ALIAS,
        version=mv.version,
    )

    # 複製最佳模型的混淆矩陣供 Streamlit 前端快速顯示
    shutil.copy2(best_entry["cm_path"], MLOPS_CONFUSION_MATRIX_PATH)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # 4. 儲存摘要 JSON 給 FastAPI / Streamlit / BentoML 讀取
    clean_runs = [{k: v for k, v in r.items() if k != "cm_path"} for r in run_summaries]
    summary = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "tracking_uri": tracking_uri,
        "experiment_name": MLFLOW_EXPERIMENT_NAME,
        "registered_model_name": MLFLOW_REGISTERED_MODEL_NAME,
        "champion_alias": MLFLOW_CHAMPION_ALIAS,
        "champion_version": str(mv.version),
        "champion_run_id": best_entry["run_id"],
        "champion_run_name": best_entry["run_name"],
        "champion_metrics": best_entry["metrics"],
        "feature_cols": FEATURE_COLS,
        "genre_labels": labels,
        "signature_inputs": best_entry["signature_inputs"],
        "signature_outputs": best_entry["signature_outputs"],
        "runs": clean_runs,
    }
    MLOPS_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n============================================================")
    print(f"[DONE] 最佳模型已註冊：{MLFLOW_REGISTERED_MODEL_NAME} v{mv.version} (@{MLFLOW_CHAMPION_ALIAS})")
    print(f"       Run 名稱：{best_entry['run_name']}")
    print(f"       Test Accuracy={best_entry['metrics']['test_accuracy']:.4f} | Test F1={best_entry['metrics']['test_f1_macro']:.4f}")
    print(f"       摘要檔：{MLOPS_SUMMARY_PATH}")
    print("============================================================")
    return summary


if __name__ == "__main__":
    train_and_track()
