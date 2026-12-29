# BentoML 模型推論服務 Dockerfile（Chapter 9 容器化部署）
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    "bentoml>=1.3.0,<1.5.0" \
    "mlflow>=2.17.0,<3.0.0" \
    "scikit-learn>=1.4.0,<1.7.0" \
    "pandas>=2.2.0" \
    "numpy>=1.26.0,<2.2.0" \
    "pydantic>=2.7.0" \
    "matplotlib>=3.8.0" \
    "sqlalchemy>=2.0.30,<2.1.0" \
    "psycopg[binary]>=3.1.18" \
    "python-dotenv>=1.0.1"

COPY . .

EXPOSE 3000

# 建置期先訓練並匯出模型至 BentoML Model Store（若容器啟動時未掛載外部 Store）
CMD ["sh", "-c", "python -m mlops.train_genre_classifier && python -m mlops.export_to_bentoml && bentoml serve bentoml_service.service:MusicGenreClassifierService --host 0.0.0.0 --port 3000"]
