# Vera AI: Grounded Gemini Context Orchestrator & Engagement Agent

**GitHub Repository:** [https://github.com/ayushbhardwaj552/updated-veera-ai](https://github.com/ayushbhardwaj552/updated-veera-ai)  
**Live Deployment (Render):** [[https://vera-ai-bbob.onrender.com](https://updated-veera-ai.onrender.com)](https://updated-veera-ai.onrender.com)

Vera AI is a FastAPI-based backend and interactive WhatsApp simulator built for the **magicpin AI Challenge**. It ingests versioned business, customer, category, and trigger contexts, composes concise, grounded WhatsApp outreach messages using Google Gemini (`gemini-3.1-flash-lite` via `google-genai`) with category- and trigger-specific deterministic fallbacks, and routes inbound replies through a multi-intent conversation guard.

---

## 1. Challenge Problem Statement

> **Note on assignment documentation:** The original external challenge specification document is not present in this repository. The problem statement, API contract, and evaluation workflows documented below are derived strictly from the implemented source code, Pydantic schemas, static datasets, and evaluation scripts in this project.

Local SMB merchants (dentists, restaurants, salons, gyms, and pharmacies) need timely, context-grounded WhatsApp outreach—both **proactively** (driven by business metrics, research/compliance digests, festivals, review trends, or customer recall triggers) and **reactively** (responding to merchant or customer replies).

To pass an automated judge harness reliably, the service must:

1. Ingest out-of-order or repeated context updates idempotently (`POST /v1/context`), rejecting stale versions with `409 Conflict`.
2. Evaluate triggers (`POST /v1/tick`) using verified facts from category, merchant, and optional customer contexts without fabricating numbers or offers.
3. Deduplicate outbound triggers via `suppression_key` and enforce a `320`-character WhatsApp body limit.
4. Route inbound replies (`POST /v1/reply`) safely—detecting opt-outs, auto-responder loops, off-topic queries, technical domain questions, and merchant commitments.
5. Support health inspection (`GET /v1/healthz`), runtime metadata (`GET /v1/metadata`), and state reset (`POST /v1/teardown`) within low latency budgets.

---

## 2. Solution Approach & Architecture

Vera 2.0 separates **state ingestion**, **deterministic decisioning**, and **LLM semantic fallback**:

- **Idempotent In-Memory State Store ([`state_store.py`](state_store.py)):** Stores category, merchant, customer, and trigger payloads in Python dictionaries guarded by `asyncio.Lock`. Same-version re-posts return an idempotent `200 OK` no-op; strictly older versions (`version < current`) return `409 Conflict`. Tracks `sent_suppression_keys`, cooldowns, and conversation turns.
- **Grounded Gemini-First Composer with Deterministic Fallback ([`llm_composer.py`](llm_composer.py)):** Compresses context payloads into a role-aware `composition_brief` + trimmed signals, invokes Google Gemini (`gemini-3.1-flash-lite` via `google-genai`), verifies generated bodies against context offers/prices/percentages (`_find_ungrounded_claims`), and falls back cleanly to category- and trigger-specific templates when Gemini is unconfigured, throttled, or times out.
- **Zero-LLM Reactive Guard ([`conversation_guard.py`](conversation_guard.py)):** Evaluates incoming `/v1/reply` messages with rule-based intent priority (auto-reply loop escalation across conversations, hostile opt-outs, off-topic tasks, dentist AERB X-ray follow-ups, cancellation, rescheduling, busy cooldowns, declines, slot choices, price/margin objections, and commitments) before delegating open-ended replies to `LLMComposer` + anti-repetition checks.
- **Output Normalization ([`validator.py`](validator.py)):** Sanitizes internal tokens/raw decimal rates, strips URLs and generic preambles, and clamps message bodies cleanly at sentence boundaries without cutting mid-sentence.
- **Interactive Simulator Dashboard ([`static/index.html`](static/index.html)):** Served at `/` to inspect live state, run the 30 demo pairs (`static/demo_pairs.json`) or 100 expanded pairs (`static/expanded_triggers.json`), simulate multi-turn replies, and test stale-version conflicts.

---

## 3. System Architecture Diagram

```mermaid
flowchart LR
    Client["Judge Harness / Simulator UI"] --> API["FastAPI App (main.py)"]

    API --> Context["POST /v1/context"]
    Context --> ValidateCtx["Pydantic Schema Validation (schemas.py)"]
    ValidateCtx --> Store["AsyncContextStore (state_store.py)"]

    API --> Tick["POST /v1/tick"]
    Tick --> Resolve["Urgency Sort, Opt-out & Expiry Filter"]
    Resolve --> Gemini["Gemini Composer (gemini-3.1-flash-lite) + Grounding Check"]
    Gemini -- "Valid & Grounded" --> Validator["ResponseValidator (validator.py)"]
    Gemini -- "No Key / Error / Timeout" --> CtxFallback["Category & Trigger Deterministic Fallback"]
    CtxFallback --> Validator
    Validator --> Suppress["Reserve suppression_key & Attach Template Params"]

    API --> Reply["POST /v1/reply"]
    Reply --> ConvStore["ConversationStore (state_store.py)"]
    ConvStore --> Guard["ConversationGuard (conversation_guard.py)"]
    Guard -- "Auto-reply / Opt-out / Off-topic / Tech / Commit" --> ReplyOut["send / wait / end"]
    Guard -- "Unmatched (LLM COMPOSE STUB)" --> LLMReply["LLMComposer.generate_action"]
    LLMReply --> ReplyOut

    API --> Health["GET /v1/healthz"]
    API --> Meta["GET /v1/metadata"]
    API --> Teardown["POST /v1/teardown"]
```

---

## 4. Key Features & Implemented Capabilities

- **Versioned Context Ingestion:** Validates `category`, `merchant`, `customer`, and `trigger` payloads with Pydantic v2 (`extra="allow"`) and enforces monotonic version checks (`409 Conflict` on stale pushes).
- **Proactive Trigger Routing:** Resolves trigger -> merchant -> category -> optional customer relationships and sets `send_as` (`"merchant_on_behalf"` when `customer_id` is present, otherwise `"vera"`).
- **Suppression-Key Deduplication:** Prevents duplicate sends for the same `suppression_key` within the active process state.
- **Deterministic Domain Templates:** Covers canonical merchant triggers (`research_digest`, `festival_upcoming`, `review_theme_emerged`, `active_planning_intent`, `gbp_unverified`, `corporate_thali_planning`, `competitor_opened`, `curious_ask_due`, `dormant_with_vera`, `ipl_match_today`, `milestone_reached`, `perf_dip`, `perf_spike`, `regulation_change`, `supply_alert`, `category_seasonal`, `renewal_due`, `cde_opportunity`, `winback_eligible`, `seasonal_perf_dip`) and customer triggers (`recall_due`, `customer_lapsed_soft`, `customer_lapsed_hard`, `appointment_tomorrow`, `trial_followup`, `chronic_refill_due`, `wedding_package_followup`).
- **Multi-Provider LLM Fallback:** Supports `openrouter`, `openai`, and `gemini` (`google-genai`) with JSON-schema enforcement and retry correction prompts.
- **Reactive Conversation Guard:** Handles auto-responder loop detection, hostile opt-outs, off-topic tax/GST/accounting requests, dentist X-ray/AERB technical questions, and explicit merchant commitments without LLM latency.
- **Built-in Web Dashboard & Simulator:** Single-page UI at `/` backed by [`static/demo_pairs.json`](static/demo_pairs.json) (30 pairs) and [`static/expanded_triggers.json`](static/expanded_triggers.json) (100 pairs).

---

## 5. How the System Works (Step-by-Step)

### Proactive Flow (`/v1/context` -> `/v1/tick`)
1. Caller pushes `category`, `merchant`, optional `customer`, and `trigger` objects via `POST /v1/context`.
2. `AsyncContextStore.put_if_newer()` checks whether `version > stored_version` and stores the validated JSON payload under `(scope, context_id)`.
3. Caller sends `POST /v1/tick` with `available_triggers`.
4. `main.py` iterates over up to `20` trigger IDs (`body.available_triggers[:20]`), resolves `trigger`, `merchant`, `category` (looked up by `context_id == merchant["category_slug"]`), and optional `customer`.
5. `LLMComposer.generate_action()` runs:
   - First checks `_golden_action()` (which includes `_template_action()`).
   - If `USE_DETERMINISTIC_TEMPLATES` is truthy (`1`/`true`/`yes`), checks `_deterministic_action()`.
   - Otherwise serializes `composition_brief` + `raw_context` and calls `_call_llm()` up to `max_retries + 1` (`3`) times.
   - If the LLM raises an error (e.g., missing API key, network failure) or returns invalid JSON on all attempts, returns `_contextual_fallback_action()`.
6. `main.py` injects `conversation_id`, `merchant_id`, `customer_id`, `send_as`, `trigger_id`, and `suppression_key`, normalizes via `ResponseValidator.normalize_action()`, reserves `suppression_key`, and appends the action to `{"actions": [...]}`.

### Reactive Flow (`/v1/reply`)
1. Caller sends `POST /v1/reply` with `conversation_id`, `from_role`, `message`, `received_at`, `turn_number`, and optional `merchant_id` / `customer_id`.
2. `ConversationStore.append_turn()` appends the turn to in-memory `conversations[conversation_id]`.
3. `ConversationGuard.route()` evaluates deterministic rules in priority order (see Section 7).
4. If `ConversationGuard` returns a concrete response (`body != "[LLM COMPOSE STUB]"`), `ResponseValidator.normalize_action()` returns it immediately.
5. Otherwise, `main.py` verifies `merchant_id`, `merchant`, and `category` exist (returning `{"action": "wait", "wait_seconds": 300, "rationale": "LLM timeout fallback."}` if missing) and calls `LLMComposer.generate_action(category, merchant, {}, None, history)`.

---

## 6. LLM Integration & Model Details

`LLMComposer` ([`llm_composer.py`](llm_composer.py)) uses the official **`google-genai`** SDK directly with Google's Gemini API (`LLM_PROVIDER=gemini`):

| Setting | Value | Notes |
| :--- | :--- | :--- |
| Provider | `gemini` | Only Gemini is supported (no OpenRouter or OpenAI dependencies) |
| SDK Used | `google-genai` (`genai.Client`) | Uses async client `client.aio` with `HttpOptions(timeout=...)` and JSON output mode |
| Default Model | `gemini-3.1-flash-lite` | Free-tier eligible model verified via live `models.list()` + connectivity checks |
| API Key Env Var | `GEMINI_API_KEY` (fallback: `GOOGLE_API_KEY`) | Loaded from environment or local `.env` at startup |

- **Startup vs. runtime key behavior:** API keys are **not** required to start FastAPI or run tests. When `GEMINI_API_KEY` is missing or Gemini returns `429`/`503`/timeout, `LLMComposer` automatically falls back to `_contextual_fallback_action()` (proactive) or `_deterministic_reply_fallback()` (reply).
- **Zero-fabrication grounding check:** Every Gemini response is checked by `_find_ungrounded_claims()` against verified context numbers, active non-expired offers, and promo phrases before sending.

---

## 7. Conversation Guard & Decision-Making Logic

`ConversationGuard.route()` ([`conversation_guard.py`](conversation_guard.py)) executes in the following exact order:

1. **Auto-Reply & Loop Detection (`_merchant_auto_reply_count`):**
   - Matches `CANNED_AUTO_REPLY_RE` (e.g., `"thank you for contacting"`, `"out of office"`, `"automated reply"`) or `SequenceMatcher` similarity `> 0.85` against the merchant's previous message (`merchant_auto_replies[merchant_id]`).
   - Count `1`: `action: "send"` — asks the human when they are back.
   - Count `2`: `action: "wait"`, `wait_seconds: 14400` — backs off for 4 hours.
   - Count `>= 3`: `action: "end"` — terminates the loop.
2. **Hostile / Opt-Out Detection (`HOSTILE_OPT_OUT_RE`):** Matches `\b(stop|spam|useless|don'?t message|unsubscribe|not interested)\b` -> `action: "end"`.
3. **Off-Topic Boundary (`OFF_TOPIC_RE`):** Matches `\b(gst|tax|loan|filing|ca|accountant)\b` -> `action: "end"`.
4. **Dental Technical Follow-Up (`_technical_followup`):** If `category_slug == "dentists"` and `DENTAL_TECH_RE` matches (`x-ray`, `d-speed`, `aerb`, `radiation`, `opg`, `cbct`, etc.), returns a clinic-specific `send` action referencing clinic `calls` and `directions`.
5. **Commitment Detection (`COMMITMENT_RE`):** Matches `\b(yes|let'?s do it|go ahead|send it|sure|confirm)\b`, sets `intent_actioned = True`, and returns `action: "send"` asking to confirm sending.
6. **Pass-Through to LLM Composer:** Returns `body: "[LLM COMPOSE STUB]"`, which `main.py` intercepts and routes to `LLMComposer.generate_action()`.

---

## 8. Context Management & State Handling

All runtime state lives in module-level dictionaries in [`state_store.py`](state_store.py):

- `contexts: dict[tuple[str, str], dict]` — Protected by `AsyncContextStore._lock` (`asyncio.Lock`), keyed by `(scope, context_id)`.
- `sent_suppression_keys: set[str]` — Deduplicates `/v1/tick` actions; empty suppression keys are never blocked.
- `conversations: dict[str, list[dict]]` — Protected by `ConversationStore._lock`, keyed by `conversation_id`.
- `merchant_auto_replies: dict[str, dict]` — Tracks `{last_msg, count}` keyed by `merchant_id`.

> **Persistence & Worker Constraint:** There is **no Redis, PostgreSQL, or disk persistence**. Because state is volatile in-memory Python data structures, the server **must** run with `--workers 1`. Any restart, redeploy, or Render Free-tier spin-down clears all stored contexts, conversations, and suppression keys.

---

## 9. Technology Stack

| Component | Technology / Version in Repo | Purpose |
| :--- | :--- | :--- |
| Web Framework | `fastapi` ([`requirements.txt`](requirements.txt)) | REST endpoints, OpenAPI schema, exception handling, static serving |
| ASGI Server | `uvicorn` ([`requirements.txt`](requirements.txt)) | Single-worker ASGI server (`--workers 1`) |
| Schema Validation | `pydantic` v2 ([`schemas.py`](schemas.py)) | Strict request validation and flexible payload schemas (`ConfigDict`) |
| Gemini Client | `google-genai` | Official Gemini API client (`gemini-3.1-flash-lite` default) |
| Language / Container | Python `3.11+` (`python:3.11-slim` in [`Dockerfile`](Dockerfile)) | Runtime (`datetime.UTC` requires Python >= 3.11) |
| Frontend UI | Vanilla JS + Tailwind CDN ([`static/index.html`](static/index.html)) | Runtime monitor and WhatsApp simulator |

---

## 10. Project Directory Structure

```text
.
├── .dockerignore               # Excludes .env, .git, venv/.venv, __pycache__, submission.jsonl from Docker context
├── .env.example                # Placeholder environment variables template
├── .gitignore                  # Excludes venv/, .venv/, __pycache__/, *.py[cod], .env*, logs/temp files
├── Dockerfile                  # python:3.11-slim image binding 0.0.0.0:${PORT:-8080} with --workers 1
├── README.md                   # Project documentation
├── bot.py                      # Sync challenge adapter compose(category, merchant, trigger, customer)
├── conversation_guard.py       # Rule-based reactive reply guard (opt-out, auto-reply, off-topic, tech, commit)
├── conversation_handlers.py    # Adapter respond(state, merchant_message) / handle_reply(...)
├── evaluate_expanded.py        # CLI evaluation script against http://localhost:8080 (requires external dataset)
├── generate_submission.py      # Generates 30-record submission.jsonl from external dataset via /v1/tick
├── llm_composer.py             # Golden/deterministic templates + OpenRouter/OpenAI/Gemini fallback composer
├── main.py                     # FastAPI application entry point (main:app) and /v1/* HTTP routes
├── requirements.txt            # Python dependencies (fastapi, uvicorn, pydantic, openai, google-genai)
├── schemas.py                  # Pydantic v2 models for contexts, triggers, tick, and reply contracts
├── state_store.py              # Async in-memory context, suppression, conversation, and auto-reply stores
├── submission.jsonl            # 30 generated canonical JSONL output records
├── validator.py                # ResponseValidator: preamble stripping, 320-char clamping, action normalization
└── static/
    ├── demo_pairs.json         # 30 demo test pairs embedded for the web simulator
    ├── expanded_triggers.json  # 100 expanded test pairs for batch simulation in the web UI
    └── index.html              # WhatsApp simulator & live state monitor UI served at /
```

---

## 11. API Documentation

Base URL (local): `http://localhost:8080`  
Base URL (live): `https://vera-ai-bbob.onrender.com`

| Method | Path | Description | Auth |
| :--- | :--- | :--- | :--- |
| `GET`, `HEAD` | `/` | Serves the WhatsApp Simulator UI ([`static/index.html`](static/index.html)) | None |
| `GET` | `/static/*` | Serves static JSON and UI files | None |
| `GET` | `/v1/healthz` | Returns process health, uptime, and loaded context counts | None |
| `GET` | `/v1/metadata` | Returns team, active `model via provider`, approach, and version metadata | None |
| `POST` | `/v1/context` | Ingests versioned `category`, `merchant`, `customer`, or `trigger` payloads | None |
| `POST` | `/v1/tick` | Evaluates up to 20 `available_triggers` and returns outbound `actions` | None |
| `POST` | `/v1/reply` | Routes an inbound turn through `ConversationGuard` / `LLMComposer` | None |
| `POST` | `/v1/teardown` | Clears all in-memory contexts, conversations, auto-replies, and suppression keys | None |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | Interactive Swagger UI, ReDoc, and OpenAPI 3.1.0 schema | None |

### `GET /v1/healthz`
**Response (`200 OK`):**
```json
{
  "status": "ok",
  "uptime_seconds": 88,
  "contexts_loaded": {
    "category": 0,
    "merchant": 0,
    "customer": 0,
    "trigger": 0
  }
}
```

### `GET /v1/metadata`
**Response (`200 OK`):**
```json
{
  "team_name": "Ayush Bhardwaj",
  "team_members": ["Ayush Bhardwaj"],
  "model": "gemini-3.1-flash-lite via gemini",
  "approach": "Gemini-backed grounded hybrid + category-aware deterministic context router",
  "contact_email": "2023kuec2048@iiitkota.ac.in",
  "version": "1.0.0",
  "submitted_at": "2026-04-26T08:00:00Z"
}
```

### `POST /v1/context`
**Request (`ContextPush`):**
- Required: `scope` (`"category" | "merchant" | "customer" | "trigger"`), `context_id` (`str`), `version` (`int >= 0`), `payload` (`dict`), `delivered_at` (ISO-8601 `datetime`).
- **Important:** For `category` contexts, set `context_id` equal to `payload.slug` (e.g., `"restaurants"`) so `merchant.category_slug` resolves during `/v1/tick` and `/v1/reply`.

```json
{
  "scope": "merchant",
  "context_id": "m_demo_001",
  "version": 1,
  "delivered_at": "2026-12-13T10:00:00Z",
  "payload": {
    "merchant_id": "m_demo_001",
    "category_slug": "restaurants",
    "identity": {
      "name": "Demo Bistro",
      "locality": "Indiranagar",
      "city": "Bengaluru",
      "owner_first_name": "Rohan"
    },
    "performance": {
      "window_days": 30,
      "views": 1200,
      "calls": 45,
      "directions": 80,
      "ctr": 0.042
    }
  }
}
```
**Responses:**
- `200 OK`: `{"accepted": true, "ack_id": "ack_m_demo_001_v1", "stored_at": "2026-12-13T10:00:00.123Z"}`
- `409 Conflict`: `{"accepted": false, "reason": "stale_version", "current_version": 1}`
- `400 Bad Request`: `invalid_scope`, `invalid_payload`, or `validation_error` (note: FastAPI `RequestValidationError` on `/v1/context` is customized to return `400` instead of `422`).

### `POST /v1/tick`
**Request (`TickRequest`):**
- Required: `now` (`datetime`)
- Optional: `available_triggers` (`list[str]`, defaults to `[]`; processes first `20` items)

```json
{
  "now": "2026-12-13T10:05:00Z",
  "available_triggers": ["trg_demo_001"]
}
```
**Responses:**
- `200 OK`:
```json
{
  "actions": [
    {
      "action": "send",
      "body": "...",
      "cta": "natural_question",
      "rationale": "...",
      "conversation_id": "conv_m_demo_001_trg_demo_001_1765620300000",
      "merchant_id": "m_demo_001",
      "customer_id": null,
      "send_as": "vera",
      "trigger_id": "trg_demo_001",
      "suppression_key": "review_theme:m_demo_001:2026-W50"
    }
  ]
}
```
- `400 Bad Request`: `{"error": "validation_error", "details": [...]}`

### `POST /v1/reply`
**Request (`ReplyRequest`):**
- Required: `conversation_id`, `from_role`, `message`, `received_at` (`datetime`), `turn_number` (`int >= 0`)
- Optional: `merchant_id`, `customer_id`

```json
{
  "conversation_id": "conv_demo_001",
  "merchant_id": "m_demo_001",
  "customer_id": null,
  "from_role": "merchant",
  "message": "STOP messaging me",
  "received_at": "2026-12-13T10:06:00Z",
  "turn_number": 1
}
```
**Responses:**
- `200 OK` (Action object: `send`, `wait` with `wait_seconds`, or `end` with `rationale`)
- `400 Bad Request`: `{"error": "validation_error", "details": [...]}`

### `POST /v1/teardown`
Clears all in-memory state (`contexts`, `sent_suppression_keys`, `merchant_auto_replies`, `conversations`).
- **Response (`200 OK`):** `{"status": "success", "message": "State cleared"}`
- **Warning:** Because `/v1/teardown` is unauthenticated and resets global process memory, avoid calling it against a shared production instance unless you intend to wipe all active state.

---

## 12. Installation & Local Setup

**Prerequisites:** Python `3.11+` (`main.py` uses `datetime.UTC`, which was introduced in Python 3.11; Docker uses `python:3.11-slim`).

### Windows (PowerShell)
```powershell
git clone https://github.com/ayushbhardwaj552/updated-veera-ai.git
cd updated-veera-ai
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Linux / macOS (Bash)
```bash
git clone https://github.com/ayushbhardwaj552/updated-veera-ai.git
cd updated-veera-ai
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

---

## 13. Environment Variables

> **Security:** Never commit `.env` or real API keys. Use `.env.example` as a placeholder template locally and configure real keys in Render's Environment settings.

| Variable | Default / Fallback | Required? | Description |
| :--- | :--- | :--- | :--- |
| `LLM_PROVIDER` | `"gemini"` | Yes (fixed) | Provider selector (`"gemini"`) |
| `GEMINI_API_KEY` | *(none)* | Required for live Gemini generation | Google Gemini API key (falls back to `GOOGLE_API_KEY`) |
| `GOOGLE_API_KEY` | *(none)* | No | Alternate key checked if `GEMINI_API_KEY` is unset |
| `LLM_MODEL` | `"gemini-3.1-flash-lite"` | No | Overrides default Gemini Flash/Flash-Lite model |
| `LLM_TIMEOUT_SECONDS` | `"12.0"` | No | Request timeout per Gemini call in seconds |
| `USE_DETERMINISTIC_TEMPLATES` | `""` (false) | No | Set to `true` / `1` / `yes` to force deterministic templates without calling Gemini |
| `TEAM_NAME` | `"Ayush Bhardwaj"` | No | Returned by `GET /v1/metadata` |
| `TEAM_MEMBERS` | `"Ayush Bhardwaj"` | No | Comma-separated list returned by `GET /v1/metadata` |
| `MODEL_NAME` | `"{model} via {provider}"` | No | Overrides `model` string in `GET /v1/metadata` |
| `CONTACT_EMAIL` | `"2023kuec2048@iiitkota.ac.in"` | No | Returned by `GET /v1/metadata` |
| `APP_VERSION` | `"1.0.0"` | No | FastAPI version and `/v1/metadata` `version` |
| `SUBMITTED_AT` | `"2026-04-26T08:00:00Z"` | No | Returned by `GET /v1/metadata` |

---

## 14. Running Locally

Start FastAPI via Uvicorn (`main:app`):

```bash
# Single-worker mode matching Docker/production state semantics
uvicorn main:app --host 0.0.0.0 --port 8080 --workers 1

# Or with auto-reload during development
uvicorn main:app --reload --host 0.0.0.0 --port 8080
```

Once running:
- **WhatsApp Simulator UI:** `http://localhost:8080/`
- **Swagger Docs:** `http://localhost:8080/docs`
- **Health Check:** `http://localhost:8080/v1/healthz`

---

## 15. Docker & Render Deployment

### Local Docker
[`Dockerfile`](Dockerfile) uses `python:3.11-slim`, installs [`requirements.txt`](requirements.txt), and binds `0.0.0.0:${PORT:-8080}` with `--workers 1`:

```bash
docker build -t vera-ai .
docker run -d -p 8080:8080 --env-file .env --name vera-ai vera-ai
curl http://localhost:8080/v1/healthz
```

### Render Configuration
Deploy as a **Render Web Service** connected to `ayushbhardwaj552/updated-veera-ai` (`main` branch):
- **Runtime:** `Docker` (auto-detects [`Dockerfile`](Dockerfile))
- **Health Check Path:** `/v1/healthz`
- **Port Handling:** Render injects `$PORT`; `Dockerfile` executes `uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1`.
- **Environment Variables:** Set `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=<your-gemini-api-key>`, `LLM_MODEL=gemini-3.1-flash-lite`, `TEAM_NAME=Ayush Bhardwaj`, `TEAM_MEMBERS=Ayush Bhardwaj`, `CONTACT_EMAIL=2023kuec2048@iiitkota.ac.in`.

---

## 16. Automated Tests & Verification

```bash
python -m unittest discover -s tests -v
python evaluate_suite.py
```

- Automated unit, API integration, and adversarial dataset tests live in [`tests/`](tests/) (`test_unit.py`, `test_api_integration.py`, `test_adversarial.py`).
- [`generate_submission.py`](generate_submission.py) generates 30 validated records into [`submission.jsonl`](submission.jsonl) using [`static/demo_pairs.json`](static/demo_pairs.json) when no external dataset override is set.
- [`evaluate_suite.py`](evaluate_suite.py) runs local heuristic checks across the 30 canonical pairs, 100 expanded pairs, reply guard suites, and protocol checks.

### Known Limitations
- **Volatile In-Memory State:** Contexts, suppression keys, cooldowns, and conversation histories live in Python memory in [`state_store.py`](state_store.py) and reset on restart or spin-down; run with `--workers 1`.
- **Unauthenticated Endpoints:** `/v1/*` routes and `/v1/teardown` carry no authentication layer, matching the challenge harness contract.
