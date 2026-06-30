import asyncio
import json
import os
import time
from typing import Literal, Optional, List, Tuple

from dotenv import load_dotenv
load_dotenv()

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

# ── Config ────────────────────────────────────────────────────────────────────
# Groq is free (generous rate limits) and OpenAI-compatible — get a key at console.groq.com
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"  # free tier, fast, strong at structured output

SYSTEM_PROMPT = """You are a sentiment analysis API.
For each input text respond ONLY with a valid JSON object — no markdown, no explanation.
Keys required:
  "sentiment"  : one of "positive", "negative", "neutral"
  "confidence" : float 0.0–1.0
  "key_phrase" : 2-5 word phrase capturing the sentiment
Example: {"sentiment":"positive","confidence":0.93,"key_phrase":"incredibly fast and easy"}"""

# ── Pydantic schemas ──────────────────────────────────────────────────────────
class SentimentResult(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float = Field(ge=0.0, le=1.0)
    key_phrase: str

class JobRequest(BaseModel):
    prompts: List[str]
    concurrency: int = Field(default=3, ge=1, le=10)

class JobResult(BaseModel):
    id: int
    text: str
    result: Optional[SentimentResult] = None
    status: Literal["done", "error"]
    error: Optional[str] = None
    duration_ms: int

class BatchResponse(BaseModel):
    total: int
    completed: int
    errors: int
    total_tokens: int
    results: List[JobResult]

# ── Groq API call with retry ──────────────────────────────────────────────────
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(min=1, max=8),
    reraise=True,
)
async def call_groq(client: httpx.AsyncClient, text: str) -> Tuple[SentimentResult, int]:
    """Call Groq's chat completions API (OpenAI-compatible), return (parsed result, tokens used)."""
    response = await client.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
            "content-type": "application/json",
        },
        json={
            "model": GROQ_MODEL,
            "max_tokens": 256,
            "response_format": {"type": "json_object"},  # forces valid JSON output
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        },
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()

    raw_text = data["choices"][0]["message"]["content"]
    tokens = data["usage"]["total_tokens"]

    parsed = json.loads(raw_text)
    result = SentimentResult(**parsed)   # Pydantic validation
    return result, tokens

# ── Semaphore-bounded batch processing ───────────────────────────────────────
async def process_one(
    job_id: int,
    text: str,
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
) -> Tuple[JobResult, int]:
    """Process a single job inside the semaphore."""
    async with sem:
        t0 = time.monotonic()
        try:
            result, tokens = await call_groq(client, text)
            duration = int((time.monotonic() - t0) * 1000)
            return JobResult(
                id=job_id,
                text=text,
                result=result,
                status="done",
                duration_ms=duration,
            ), tokens
        except Exception as exc:
            duration = int((time.monotonic() - t0) * 1000)
            return JobResult(
                id=job_id,
                text=text,
                status="error",
                error=str(exc),
                duration_ms=duration,
            ), 0

async def run_batch(prompts: List[str], concurrency: int) -> BatchResponse:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:
        tasks = [
            process_one(i + 1, text, client, sem)
            for i, text in enumerate(prompts)
        ]
        raw_results = await asyncio.gather(*tasks, return_exceptions=False)

    results = [r for r, _ in raw_results]
    total_tokens = sum(t for _, t in raw_results)

    return BatchResponse(
        total=len(prompts),
        completed=sum(1 for r in results if r.status == "done"),
        errors=sum(1 for r in results if r.status == "error"),
        total_tokens=total_tokens,
        results=results,
    )

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="Batch Sentiment Analyzer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/batch", response_model=BatchResponse)
async def batch_endpoint(req: JobRequest):
    if not req.prompts:
        raise HTTPException(status_code=422, detail="prompts list cannot be empty")
    return await run_batch(req.prompts, req.concurrency)

@app.get("/api/health")
async def health():
    return {"status": "ok", "model": GROQ_MODEL}

# Serve frontend from /frontend folder
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")