# Dockerfile (placed at repo root)
FROM python:3.10-slim

WORKDIR /app

# copy only what's needed for the API
COPY api/ ./api
COPY src/ ./src
COPY requirements.txt ./requirements.txt

RUN pip install --upgrade pip
RUN pip install -r requirements.txt

# copied saved_model must be handled manually or you can mount it at runtime
# COPY saved_model /app/saved_model

WORKDIR /app/api
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "80"]
