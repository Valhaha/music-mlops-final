# FastAPI 後端服務 Dockerfile（Render / docker-compose 共用）
FROM python:3.11-slim

WORKDIR /app

# 先複製精簡相依清單，善用 Docker Layer Cache 加速建置
COPY backend/requirements-render.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 複製後端程式碼與共用的 mlops 工具模組
COPY backend ./backend
COPY mlops ./mlops

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "backend"]
