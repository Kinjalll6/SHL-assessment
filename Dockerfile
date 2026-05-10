FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# data/ dir with catalog.json, catalog.faiss, catalog_meta.pkl must be baked in
# Run scraper + build_index.py offline first, then Docker build

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
