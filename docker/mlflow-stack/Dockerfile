# Chapter 8.4: MLflow Tracking Server Dockerfile
# 使用輕量級 Python 3.11 映像檔，安裝 MLflow + PostgreSQL 驅動 + S3(MinIO) SDK
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    "mlflow>=2.17.0,<3.0.0" \
    "psycopg2-binary>=2.9.9" \
    "boto3>=1.34.0"

EXPOSE 5000

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
