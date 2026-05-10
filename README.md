# SHL Assessment Recommender

Production-ready FastAPI service for a stateless conversational SHL assessment recommender. Each `/chat` request carries the full conversation history; catalog data and FAISS vectors are built offline and loaded once at app startup.

## Setup

```bash
pip install -r requirements.txt
```

## Scrape Catalog

```bash
python -m app.scraper
```

This writes `data/catalog.json`. The scraper uses `httpx` and `BeautifulSoup4`, checks `robots.txt`, waits one second between requests, and collects Individual Test Solutions only.

## Build Index

```bash
python scripts/build_index.py
```

This writes `data/catalog.faiss` and `data/catalog_meta.pkl` using `sentence-transformers/all-MiniLM-L6-v2` and a normalized `IndexFlatIP` FAISS index.

## Run Locally

```bash
uvicorn app.main:app --reload
```

## Run Tests

```bash
pytest tests/ -v
```

## Deploy

For Render or Railway free tier:

1. Run the scraper and index build locally first so `data/catalog.json`, `data/catalog.faiss`, and `data/catalog_meta.pkl` are committed.
2. Deploy from the included `Dockerfile`.
3. Set `ANTHROPIC_API_KEY` in the service environment.
4. Expose port `8000`.

## API Examples

```bash
curl http://localhost:8000/health
```

```bash
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [
      {"role": "user", "content": "Hiring a mid-level Java developer, need cognitive and personality tests under 40 minutes"}
    ]
  }'
```
