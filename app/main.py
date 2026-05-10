from __future__ import annotations

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent import AgentController
from app.catalog import CatalogStore
from app.models import ChatRequest, ChatResponse

load_dotenv()

catalog_store: CatalogStore | None = None
agent: AgentController | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global catalog_store, agent
    catalog_store = CatalogStore(
        catalog_path=os.getenv("CATALOG_PATH", "data/catalog.json"),
        index_path=os.getenv("INDEX_PATH", "data/catalog.faiss"),
        meta_path=os.getenv("META_PATH", "data/catalog_meta.pkl"),
    )
    agent = AgentController(catalog_store)
    yield


app = FastAPI(title="SHL Assessment Recommender", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        if agent is None:
            raise RuntimeError("Agent not initialized")
        return await agent.run(request.messages)
    except Exception:
        return ChatResponse(
            reply="I encountered an error. Could you rephrase your question?",
            recommendations=[],
            end_of_conversation=False,
        )
