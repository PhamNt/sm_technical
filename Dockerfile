FROM node:24-bookworm-slim AS frontend-build
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json frontend/.npmrc ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt
COPY backend/ backend/
COPY ml/ ml/
COPY simulation/ simulation/
COPY config/ config/
COPY data/ data/
COPY --from=frontend-build /build/frontend/dist/ frontend/dist/
EXPOSE 10000
# Live sessions are process-local: keep exactly one worker.
CMD ["sh", "-c", "exec python -m uvicorn backend.app.deploy:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
