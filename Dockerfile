FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only torch keeps the image much smaller. For a GPU host, pass
# --build-arg TORCH_INDEX_URL=https://pypi.org/simple
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch==2.4.1 --index-url ${TORCH_INDEX_URL}
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/
COPY agents/ ./agents/
COPY templates/ ./templates/
COPY middleware/ ./middleware/
COPY mcp_server/ ./mcp_server/
COPY config/ ./config/
COPY agent_spec.json .

# artifacts/ (LoRA adapter + Chroma store) is mounted at runtime, not baked into the image —
# keeps the image small and lets the model be updated without a rebuild
VOLUME ["/app/artifacts"]

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
