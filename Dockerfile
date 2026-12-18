# Petroleum Station SOP Monitor SOP Monitor - lightweight ONNX CPU image (no PyTorch needed)
# Python 3.11 slim image with OpenCV, FFmpeg and ONNX Runtime

FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serve.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY . .

EXPOSE 8000 8501

ENV GOPETROL_DATA_ROOT=/data \
    GOPETROL_INFERENCE_BACKEND=onnx \
    GOPETROL_DEMO_IMGSZ=640
VOLUME ["/data", "/app/models", "/app/runs"]

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
