# Backend image (FastAPI + YuNet/SFace on ONNX Runtime). The React frontend is deployed
# separately on Vercel, which forwards /api and /media here (see frontend/vercel.json).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ATT_DATA_DIR=/var/data

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY face_engine.py enroll.py attendance.py db_query.py download_models.py ./
COPY licenses_update/ licenses_update/
COPY webapp/ webapp/

# Bake the models into the image (SHA-256 verified) so cold starts don't download them.
RUN python download_models.py

EXPOSE 8000
# One worker: background job state is kept in memory (webapp/jobs.py).
CMD ["sh", "-c", "uvicorn webapp.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
