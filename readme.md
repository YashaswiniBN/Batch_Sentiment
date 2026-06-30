# Batch Sentiment Analyzer

An async batch-processing pipeline that classifies the sentiment of multiple text inputs in parallel using an LLM (Groq's `llama-3.3-70b-versatile`), with bounded concurrency, automatic retries, and schema-validated structured output.

Built to explore real-world patterns for working with LLM APIs at scale: rate limiting, fault tolerance, and response validation, wrapped in a small FastAPI backend with a live dashboard frontend.

## Demo

![Batch sentiment dashboard](screenshot/Screenshot%202026-06-30%20at%2010.29.39 PM.png)


## Features

- **Bounded concurrency** — an `asyncio.Semaphore` caps how many requests hit the LLM API at once, adjustable live from the UI (1–10 concurrent jobs).
- **Automatic retries** — failed requests retry up to 3 times with exponential backoff (`tenacity`), so transient API errors or rate limits don't fail the whole batch.
- **Schema-validated output** — every LLM response is parsed and validated against a `Pydantic` model (`sentiment`, `confidence`, `key_phrase`). Malformed responses are caught and surfaced as errors rather than crashing the pipeline.
- **Live dashboard** — a single-page frontend shows per-job status (pending → running → done/error), confidence bars, and aggregate metrics (completed count, errors, total tokens used).
- **Fault isolation** — `asyncio.gather` runs all jobs concurrently and collects results independently, so one failed job never blocks or breaks the rest of the batch.

## Tech stack

| Layer       | Tool                                  |
|-------------|----------------------------------------|
| Backend     | FastAPI, Python `asyncio`, `httpx`     |
| Validation  | Pydantic                               |
| Retries     | `tenacity`                             |
| LLM API     | Groq (OpenAI-compatible chat completions) |
| Frontend    | Vanilla HTML/CSS/JS (no framework)     |

## How it works

1. The frontend sends a list of prompts and a concurrency limit to `POST /api/batch`.
2. The backend wraps each prompt in an async task, all of which share one `asyncio.Semaphore` to cap concurrent in-flight requests.
3. Each task calls the Groq API with a system prompt that forces structured JSON output (`response_format: json_object`).
4. The raw response is parsed and validated against a `SentimentResult` Pydantic model. Invalid or failed calls retry up to 3 times with exponential backoff before being marked as errors.
5. `asyncio.gather` collects all results once every job finishes (success or failure), and the backend returns a single batch response with per-job results and aggregate stats.

```
Client ──POST /api/batch──▶ FastAPI
                               │
                  asyncio.Semaphore(concurrency)
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                 ▼
          Job 1            Job 2             Job N
       (retry x3)        (retry x3)        (retry x3)
              │                │                 │
              └────────────────┼────────────────┘
                               ▼
                     asyncio.gather(*tasks)
                               │
                               ▼
                     Validated batch response
```

## Running locally

### 1. Clone and set up

```bash
git clone https://github.com/yourusername/batch-sentiment.git
cd batch-sentiment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add your API key

Get a free key from [console.groq.com](https://console.groq.com), then:

```bash
cp .env.example .env
```

Edit `.env`:

```
GROQ_API_KEY=gsk_your_key_here
```

### 3. Run

```bash
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000`.

## Project structure

```
batch-sentiment/
├── app/
│   └── main.py          # FastAPI backend — pipeline, retry logic, validation
├── frontend/
│   └── index.html        # Dashboard UI
├── requirements.txt
├── .env.example
└── README.md
```

## Possible extensions

- Stream per-job results to the frontend via WebSockets instead of waiting for the full batch.
- Swap the LLM provider behind an interface to support OpenAI/Anthropic/Groq interchangeably.
- Persist batch history to a database for comparing runs over time.
- Add unit tests for the retry and validation logic with a mocked HTTP client.

## License

MIT