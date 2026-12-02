"""FastAPI translation and feedback API; start using: uvicorn main:app --reload.

Privacy: submissions can contain personal text. Keep local or configure an approved policy.
confidence_score is null because this model has no calibrated confidence estimator.
"""
from __future__ import annotations
import asyncio
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from model_core import LANGUAGES, Translator

ROOT = Path(__file__).resolve().parent
DB = Path(os.getenv("FEEDBACK_DB", str(ROOT / "results" / "feedback.sqlite")))
DB.parent.mkdir(parents=True, exist_ok=True)
MODEL = Translator()
INFERENCE_LOCK = threading.Lock()
app = FastAPI(title="Catanduanes Bikol Translator", version="1.0")


class TranslationRequest(BaseModel):
    source_text: str = Field(min_length=1, max_length=2000)
    source_lang: str
    target_lang: str


class TranslationResponse(BaseModel):
    source_lang: str
    target_lang: str
    source_text: str
    translated_text: str
    confidence_score: Optional[float] = None
    inference_latency_ms: float


class FeedbackRequest(BaseModel):
    source_text: str = Field(min_length=1, max_length=2000)
    translated_text: str = Field(max_length=2000)
    source_lang: str
    target_lang: str
    issue_type: str = Field(default="inaccurate", max_length=80)
    suggested_translation: Optional[str] = Field(default=None, max_length=2000)


def init_db() -> None:
    with sqlite3.connect(DB) as cx:
        cx.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_utc TEXT NOT NULL,
            source_lang TEXT NOT NULL, target_lang TEXT NOT NULL,
            source_text TEXT NOT NULL, translated_text TEXT NOT NULL,
            issue_type TEXT NOT NULL, suggested_translation TEXT
        )""")
        cx.commit()


init_db()


@app.get("/")
def homepage():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ready", "adapter_loaded": MODEL.model is not None}


def _translate_sync(req: TranslationRequest) -> TranslationResponse:
    with INFERENCE_LOCK:
        # Load the model before timing: inference_latency_ms excludes first-time startup.
        MODEL.load()
        start = time.perf_counter()
        translated = MODEL.translate(req.source_text, req.source_lang, req.target_lang)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass
        elapsed = (time.perf_counter() - start) * 1000
    return TranslationResponse(
        source_lang=req.source_lang, target_lang=req.target_lang,
        source_text=req.source_text, translated_text=translated,
        confidence_score=None,  # IMPORTANT: no calibrated confidence model exists
        inference_latency_ms=round(elapsed, 2),
    )


@app.post("/api/v1/translate", response_model=TranslationResponse)
async def translate(req: TranslationRequest):
    if req.source_lang not in LANGUAGES or req.target_lang not in LANGUAGES:
        raise HTTPException(status_code=422, detail="Invalid language code")
    try:
        return await asyncio.to_thread(_translate_sync, req)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422 if isinstance(exc, ValueError) else 503, detail=str(exc))
    except Exception as exc:
        # Do not expose internal stack traces or sensitive paths to remote clients.
        raise HTTPException(status_code=500, detail=f"Translation service failed ({type(exc).__name__}). Check server logs.")


@app.post("/api/v1/feedback")
def feedback(req: FeedbackRequest):
    if req.source_lang not in LANGUAGES or req.target_lang not in LANGUAGES:
        raise HTTPException(status_code=422, detail="Invalid language code")
    with sqlite3.connect(DB) as cx:
        cursor = cx.execute(
            """INSERT INTO feedback (created_utc,source_lang,target_lang,source_text,
               translated_text,issue_type,suggested_translation) VALUES (?,?,?,?,?,?,?)""",
            (datetime.now(timezone.utc).isoformat(), req.source_lang, req.target_lang,
             req.source_text, req.translated_text, req.issue_type, req.suggested_translation),
        )
        cx.commit()
        return {"saved": True, "feedback_id": int(cursor.lastrowid)}
