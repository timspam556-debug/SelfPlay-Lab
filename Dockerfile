FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends g++ cmake && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY native native
RUN cmake -S native -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
COPY selfplay selfplay
COPY experiments/native_gated/best.pt experiments/native_gated/best.pt
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
EXPOSE 8765
CMD ["python","-m","selfplay.demo","--host","0.0.0.0"]
