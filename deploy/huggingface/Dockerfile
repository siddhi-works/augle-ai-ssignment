FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1     && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0     --index-url https://download.pytorch.org/whl/cpu
COPY deploy/huggingface/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
ENV HF_HOME=/app/cache GEMINI_MODEL=gemini-flash-lite-latest ASK_LIMIT_PER_HOUR=30 PORT=7860
RUN mkdir -p /app/cache && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')" && chmod -R 777 /app/cache
COPY . .
EXPOSE 7860
CMD ["python", "demo.py", "--host", "0.0.0.0", "--weights", "app/model.pt"]
