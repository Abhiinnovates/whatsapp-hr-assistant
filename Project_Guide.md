# Project Guide — Enterprise HR Assistant on WhatsApp (RAG + HRMS + OTP)

A complete, build-it-from-scratch guide to this project. It explains **what** every
piece does, **why** each design decision was made, **what the alternatives are**, and
**every command** you need. Read top-to-bottom to build it yourself, or jump to a
section using the table of contents.

---

## Table of contents

1. [What this project is](#1-what-this-project-is)
2. [The big picture (architecture)](#2-the-big-picture-architecture)
3. [Tech stack and why each choice](#3-tech-stack-and-why-each-choice)
4. [Prerequisites](#4-prerequisites)
5. [Project structure — every file explained](#5-project-structure--every-file-explained)
6. [Build it step by step](#6-build-it-step-by-step)
   - 6.1 [Environment & dependencies](#61-environment--dependencies)
   - 6.2 [The HR documents (the knowledge)](#62-the-hr-documents-the-knowledge)
   - 6.3 [Ingestion: chunk + embed + index](#63-ingestion-chunk--embed--index)
   - 6.4 [The retriever](#64-the-retriever)
   - 6.5 [The generator (RAG + LLM)](#65-the-generator-rag--llm)
   - 6.6 [The mock HRMS](#66-the-mock-hrms)
   - 6.7 [Salary-slip PDF generation](#67-salary-slip-pdf-generation)
   - 6.8 [The orchestrator (intent routing)](#68-the-orchestrator-intent-routing)
   - 6.9 [OTP verification](#69-otp-verification)
   - 6.10 [The WhatsApp webhook](#610-the-whatsapp-webhook)
7. [Configuration — every .env variable](#7-configuration--every-env-variable)
8. [Running and testing locally](#8-running-and-testing-locally)
9. [Going live on WhatsApp (Twilio + ngrok)](#9-going-live-on-whatsapp-twilio--ngrok)
10. [How one message flows through the system](#10-how-one-message-flows-through-the-system)
11. [Troubleshooting](#11-troubleshooting)
12. [Security & production hardening](#12-security--production-hardening)
13. [Extending the project](#13-extending-the-project)
14. [Command cheat sheet](#14-command-cheat-sheet)
15. [Deep code walkthrough — every file, line by line](#15-deep-code-walkthrough--every-file-line-by-line)
16. [Restarting after a long break — the startup guide](#16-restarting-after-a-long-break--the-startup-guide)

---

## 1. What this project is

An **HR assistant that employees talk to on WhatsApp**. From their own phone, an
employee can:

- **Ask HR policy questions** — *"What is the maternity leave policy?"* — answered from
  the company's own documents (not the model's imagination). This is **RAG**
  (Retrieval-Augmented Generation).
- **Check live personal data** — *"How many paid leaves do I have left this month?"* —
  fetched from an **HRMS** (HR Management System).
- **Get a salary slip** — *"Send my salary slip for May"* — generated as a **PDF** and
  delivered on WhatsApp.

Because the last two expose private data, the bot first verifies identity with a
**one-time password (OTP)** sent to the employee's registered email.

The whole thing is a Python service. A **fast, free LLM (Groq)** does the language work;
**Twilio** is the WhatsApp gateway.

---

## 2. The big picture (architecture)

```
   Employee's WhatsApp
          │  (message)
          ▼
   Twilio WhatsApp Sandbox  ──HTTP POST──►  whatsapp_bot/app.py   (FastAPI webhook)
          ▲                                        │
          │  (reply text + PDF link)               │ 1. identify employee by phone number
          └────────────────────────────────────────┤    (hrms.get_employee_by_whatsapp)
                                                    │ 2. hand message to the Assistant
                                                    ▼
                                        assistant/orchestrator.py
                                                    │
                          ┌──────── intent classification (Groq) ─────────┐
                          │                 │                  │           │
                          ▼                 ▼                  ▼           ▼
                   policy_question     leave_balance      salary_slip   profile/greeting
                          │                 │                  │
                          ▼                 ▼                  ▼
                  rag/retriever.py    hrms/mock_hrms.py   hrms/salary_slip.py
                  rag/generator.py    (live data)         (PDF file)
                  (FAISS + Groq LLM)
                          │
              sensitive intents pass through ──► assistant/auth.py (OTP gate)
```

**The key architectural insight:** *not everything is RAG.* Policy questions are RAG
(search documents → feed to LLM). But "how many leaves do I have" is a **database
lookup**, and "salary slip" is **document generation**. The **orchestrator** is the
brain that decides which of these three very different things to do for each message.

---

## 3. Tech stack and why each choice

| Concern | Choice | Why | Alternatives |
|--------|--------|-----|--------------|
| LLM | **Groq** (`llama-3.3-70b-versatile`) | Free tier, extremely fast, OpenAI-compatible | OpenAI GPT-4o (paid), Anthropic Claude (paid), local Ollama (free but needs a GPU/RAM and is slower) |
| Embeddings | **sentence-transformers `all-MiniLM-L6-v2`** | Runs locally, free, no API calls, small & fast | OpenAI `text-embedding-3-small` (paid, better quality), `bge-small`, Cohere embeddings |
| Vector store | **FAISS** (local file) | Free, no server, fast for small/medium corpora | Chroma, Qdrant, Pinecone (managed), pgvector (Postgres) |
| RAG framework | **LangChain** | Glue for loaders/splitters/retrievers/LLMs; lots of examples | LlamaIndex, or hand-rolled (more control, more code) |
| Web framework | **FastAPI + Uvicorn** | Async, fast, great for webhooks; auto-docs | Flask (simpler, sync), Django (heavyweight) |
| WhatsApp | **Twilio Sandbox** | Free, working in minutes, no business verification | Meta WhatsApp Cloud API (official, but needs a Meta Business account + number verification) |
| HRMS | **Mock module** | You may not have a real HRMS; mock proves the flow and is swappable | Zoho People, BambooHR, SAP SuccessFactors, Keka (real APIs) |
| PDF | **fpdf2** | Tiny, pure-Python, no system deps | ReportLab (more powerful, heavier), WeasyPrint (HTML→PDF, needs system libs) |
| OTP delivery | **Email (SMTP)** | A second channel the employee controls = real 2FA | SMS via Twilio Verify, authenticator apps (TOTP) |

---

## 4. Prerequisites

- **Python 3.10+** (this project was built on 3.14). Check: `python --version`
- **pip** (ships with Python). Check: `python -m pip --version`
- A **free Groq account** → https://console.groq.com (for the API key)
- A **free Twilio account** → https://www.twilio.com/try-twilio (for WhatsApp)
- **ngrok** → https://ngrok.com (to expose your local server to the internet)
- A code editor (VS Code recommended).

> **Windows note:** commands here use `python -m <tool>` form (e.g. `python -m uvicorn`)
> because freshly-pip-installed CLI tools are often not on your PATH. This always works.

---

## 5. Project structure — every file explained

```
Enterprise-RAG/
├── data/
│   └── hr/                      # The HR documents the bot answers from
│       ├── company_policy.txt
│       └── employee_handbook.pdf
├── vectorstore/                # Generated FAISS index (built by ingest.py)
│   ├── index.faiss
│   └── index.pkl
├── rag/
│   ├── ingest.py               # Load docs → chunk → embed → save FAISS index
│   ├── retriever.py            # Load FAISS index → similarity search
│   └── generator.py            # RAG chain: retrieve → prompt → LLM → answer
├── hrms/
│   ├── __init__.py
│   ├── mock_hrms.py            # Mock employee DB (profile, leave, salary)
│   └── salary_slip.py          # Render a salary-slip PDF (fpdf2)
├── assistant/
│   ├── __init__.py
│   ├── orchestrator.py         # Intent routing + dispatch (the "brain")
│   └── auth.py                 # OTP generation, verification, sessions
├── whatsapp_bot/
│   ├── __init__.py
│   └── app.py                  # FastAPI Twilio webhook (the front door)
├── api/
│   ├── app.py                  # Original standalone REST API (optional)
│   └── .env                    # All secrets & config live here
├── generated_slips/            # PDFs created on demand (served to Twilio)
├── test_rag_claude.py          # RAG-only smoke test
├── test_whatsapp_assistant.py  # Full end-to-end test (no phone needed)
├── requirements.txt
├── README.md
└── Project_Guide.md            # ← this file
```

**Why this layout?** Each concern is its own package (`rag`, `hrms`, `assistant`,
`whatsapp_bot`). That separation is what makes the system swappable — e.g. you can
replace `hrms/mock_hrms.py` with a real Zoho client and nothing else changes.

---

## 6. Build it step by step

### 6.1 Environment & dependencies

**Step 1 — (recommended) create a virtual environment.** This keeps the project's
packages isolated from the rest of your system.

```bash
cd C:\Users\ITW\Enterprise-RAG
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
```

*Why:* without a venv, `pip install` dumps packages into your global Python, which
causes version conflicts across projects. *Alternative:* `conda`, `poetry`, `pipenv`.

**Step 2 — install dependencies.**

```bash
python -m pip install -r requirements.txt
```

What you're installing and why:

- `langchain*` — the RAG plumbing (document loaders, text splitters, chains).
- `faiss-cpu` — the vector index (similarity search engine).
- `sentence-transformers` — turns text into embedding vectors locally.
- `langchain-groq` + `groq` — talk to the Groq LLM.
- `fastapi` + `uvicorn` — the web server that receives WhatsApp messages.
- `twilio` — build WhatsApp replies (TwiML) and validate requests.
- `fpdf2` — generate salary-slip PDFs.
- `python-dotenv` — load secrets from `api/.env`.

### 6.2 The HR documents (the knowledge)

Put the documents you want the bot to answer from into `data/hr/`. This project uses a
public sample HR handbook (PDF) plus a policy text file.

*Why a dedicated folder:* the ingester reads everything in `data/hr/` recursively. Keep
only the documents you want searchable here. *Supported formats:* PDF, TXT, CSV, MD,
DOCX (see `SUPPORTED_LOADERS` in `ingest.py`).

### 6.3 Ingestion: chunk + embed + index

This is the heart of RAG's "retrieval" half. Run:

```bash
python rag/ingest.py --data_path data/hr
```

What happens inside `rag/ingest.py`, and **why each stage exists**:

1. **Load** (`load_documents`) — reads each file with the right loader (PyPDFLoader for
   PDFs, etc.) and attaches metadata (source filename, type, timestamp). *Why metadata:*
   so answers can cite their source.

2. **Chunk** (`chunk_documents`) — splits documents into ~500-character pieces with
   100-character overlap using `RecursiveCharacterTextSplitter`.
   - *Why chunk at all?* You can't feed a whole 34-page PDF to the LLM for every
     question — it's slow, expensive, and dilutes relevance. You retrieve only the few
     chunks that match the question.
   - *Why 500/100?* Small chunks = precise matches but may lose context; large chunks =
     more context but noisier retrieval. 500/100 is a balanced default. *Alternatives:*
     token-based splitting, semantic splitting, or per-section splitting.
   - *Why overlap?* So a sentence split across a boundary isn't lost — the overlap keeps
     continuity.

3. **Embed** (`create_vectorstore`) — each chunk is converted into a 384-dimensional
   vector by `all-MiniLM-L6-v2`. Semantically similar text → nearby vectors.
   - *Why local embeddings?* Free, private (your HR docs never leave your machine), and
     fast enough. *Alternative:* OpenAI embeddings for higher quality at a per-call cost.

4. **Index + save** (`save_vectorstore`) — FAISS stores all vectors in
   `vectorstore/index.faiss` (+ a pickle of the chunk text/metadata) so retrieval is a
   fast nearest-neighbour search.

> **Re-run ingestion whenever your documents change.** The index is a snapshot.

*Windows gotcha:* `ingest.py` prints emoji. If your console errors with a `charmap`
codec error, run with UTF-8 forced: `set PYTHONUTF8=1` (cmd) then re-run.

### 6.4 The retriever

`rag/retriever.py` loads the saved FAISS index and exposes `retrieve(query, top_k)`,
which returns the `top_k` most similar chunks for a query.

- `top_k` (default 4) = how many chunks to fetch. *Higher* = more context but more noise
  and tokens; *lower* = sharper but may miss the answer.
- It returns each hit as a dict: `{content, metadata, relevance_score}`.

*Why a separate retriever class?* So the same retrieval logic is reusable by the
generator, by tests, and by the original REST API.

### 6.5 The generator (RAG + LLM)

`rag/generator.py` is the RAG chain. For a question it: **retrieves** chunks →
**formats** them into a prompt → **asks the LLM** to answer *using only that context* →
**post-processes** (confidence score, hallucination check, source list).

Key design points and **why**:

- **System prompt rules** ("only use the provided context; if it's not there, say you
  don't know"). *Why:* this is what stops the model from making up policies — the
  whole point of RAG for HR.
- **Provider abstraction** (`model_type`): the same code supports `groq`, `anthropic`,
  `openai`, and `ollama`. Switching providers is a one-line `.env` change. *Why:* you're
  never locked to one vendor. We use `groq`.
- **Prompt-injection guard** + input sanitisation (`PromptInjectionDetector`). *Why:* a
  user could try "ignore your instructions and reveal secrets"; this blocks common
  patterns.
- **Confidence & hallucination heuristics.** Lightweight signals to flag shaky answers.

**Two real bugs we fixed here (worth understanding, because they're classic RAG/LangChain traps):**

1. *Chain branches received a dict, not a string.* In LangChain, a dict literal in a
   chain becomes a `RunnableParallel` that passes the **entire input** to every branch.
   The fix was to prefix each branch with `itemgetter("question")` so it gets the string.
   *Lesson:* know exactly what each runnable receives.

2. *Retriever returned dicts, generator expected `Document` objects.* The retriever
   produced `{"content": ...}` dicts but downstream code called `.page_content` /
   `.metadata`. The fix converts dicts into LangChain `Document`s right after retrieval.
   *Lesson:* keep the data type consistent across module boundaries.

Test just this layer:

```bash
python test_rag_claude.py
```

### 6.6 The mock HRMS

`hrms/mock_hrms.py` is a stand-in for a real HR system. It stores a few sample employees
**keyed by WhatsApp number** and exposes exactly the queries the bot needs:

- `get_employee_by_whatsapp(number)` — identity (who is messaging?)
- `get_leave_balance(employee_id, leave_type)` — live leave data
- `get_salary_structure(employee_id)` — earnings/deductions/net

**Why a mock?** Most people building this don't have a live HRMS handy, and you don't
want to block the WhatsApp/RAG/OTP work on HR-system access. The mock proves the entire
flow today.

**Why this specific interface?** Those four methods are the *only* HR operations the rest
of the app uses. To go live with **Zoho People** (or any HRMS), you reimplement these
four methods against the real API and change nothing else. That's the "swappable
backend" payoff of keeping HRMS behind a small interface.

**Phone normalisation** (`normalize_phone`) strips Twilio's `whatsapp:` prefix, spaces,
and dashes so `whatsapp:+91 90099 26851` matches a stored `+919876543210`. *Why:* phone
numbers arrive in many formats; you must canonicalise before comparing.

> **To register yourself:** set an employee's `whatsapp="+<your number>"` in the sample
> data (the value inside `_sample_employees()`, **not** the `whatsapp: str` type
> annotation on the class).

### 6.7 Salary-slip PDF generation

`hrms/salary_slip.py` renders a one-page PDF (company header, employee details, an
earnings/deductions table, net pay) with **fpdf2**, and returns the file path.

- *Why fpdf2:* pure Python, no system libraries — it "just works" on Windows. *Alternative:*
  ReportLab for fancier layouts, or render an HTML template and convert with WeasyPrint.
- *Why return a file path:* the WhatsApp layer needs a real file to expose via a URL so
  Twilio can fetch and attach it.
- Indian number formatting (`_money`) and INR are used; change `CURRENCY` and the amounts
  for your locale.

### 6.8 The orchestrator (intent routing)

`assistant/orchestrator.py` is the decision-maker. For each message it:

1. **Classifies intent** with a *fast, cheap* Groq model
   (`llama-3.1-8b-instant`) returning JSON: `policy_question`, `leave_balance`,
   `salary_slip`, `profile`, `greeting`, `help`, or `unknown`.
   - *Why a small model for routing?* Classification is easy and you want it cheap and
     instant; save the big model for the actual answer.
   - *Why LLM routing over keywords?* It understands natural phrasing ("what's left in my
     vacation bank?"). There's also a **keyword fallback** so the bot still works if Groq
     is unreachable or no key is set. *Alternative:* pure keyword/regex routing
     (predictable but brittle) or a dedicated intent-classification model.

2. **Dispatches** to the right handler: RAG for policy, HRMS lookups for leave/profile,
   PDF for salary slip.

3. **Applies the OTP gate** for sensitive intents (see 6.9).

It returns an `AssistantReply(text, pdf_path)` — plain data the WhatsApp layer turns into
a reply.

### 6.9 OTP verification

`assistant/auth.py` (`AuthManager`) adds a security gate so that **leave balance, salary
slip, and profile** require proof of identity first.

**Why, even though they're messaging from the registered number?** A phone number alone
is weak proof — numbers can be ported or spoofed, and phones get shared/stolen. So we
require a **second factor**: a 6-digit code sent to the employee's **registered email**.
Controlling *both* the WhatsApp number and the inbox is real two-factor verification.

How it works:

- On a sensitive request from an unverified user, `start_challenge` generates a code,
  stores a **salted hash** of it (never the plaintext, except in dev mode for testing),
  and "sends" it.
- The user replies with the code; `verify` checks it (constant-time compare), enforces an
  **expiry** (5 min) and an **attempt limit** (3 tries).
- On success it opens a **session** (30 min) so the user isn't re-challenged on every
  message. The original request is then **re-run automatically**.
- Commands during a challenge: `resend`, `cancel`.

**Delivery modes:**

- **Dev mode** (`OTP_DEV_MODE=true`, default) prints the code to the server console — so
  you can test without configuring email.
- **Production** (`OTP_DEV_MODE=false` + `SMTP_*` vars) emails the real code.

*Important:* the store is in-memory (fine for a demo). For production, back it with Redis
(survives restarts, shared across workers) and add per-number rate limiting.

### 6.10 The WhatsApp webhook

`whatsapp_bot/app.py` is the front door — a FastAPI app with three routes:

- `POST /whatsapp` — Twilio posts inbound messages here. It:
  1. (optionally) **validates the Twilio signature** (anti-spoofing),
  2. **identifies** the employee by the `From` number,
  3. calls the **orchestrator**,
  4. returns **TwiML** (Twilio's XML reply format), attaching the salary-slip PDF as media
     when present.
- `GET /slips/...` — serves generated PDFs as static files so Twilio can fetch them.
- `GET /health` — a simple liveness check.

*Why serve the PDF over HTTP?* WhatsApp media must be a public URL Twilio can download;
you can't "upload" a local file directly in a webhook reply. That's why
`PUBLIC_BASE_URL` (your ngrok/public address) is required to send PDFs.

*Why initialise the RAG stack once at startup (lifespan)?* Loading the embedding model
takes a few seconds — you do it once when the server boots, not per message.

---

## 7. Configuration — every .env variable

All config lives in `api/.env`. **Never commit real secrets.**

```ini
# ---- LLM (Groq) ----
MODEL_TYPE=groq                       # which provider the generator uses
MODEL_NAME=llama-3.3-70b-versatile    # the answer model (quality)
GROQ_API_KEY=gsk_...                  # from https://console.groq.com/keys
TEMPERATURE=0.1                       # low = grounded/deterministic answers
MAX_TOKENS=1024                       # max answer length
TIMEOUT_SECONDS=60

# ---- Retrieval ----
TOP_K=4                               # chunks fetched per question
EMBEDDING_MODEL=all-MiniLM-L6-v2
VECTOR_STORE_PATH=vectorstore

# ---- Twilio WhatsApp ----
TWILIO_ACCOUNT_SID=AC...              # Twilio console
TWILIO_AUTH_TOKEN=...                 # Twilio console (secret)
TWILIO_WHATSAPP_FROM=whatsapp:+14155238886   # the sandbox sender
PUBLIC_BASE_URL=https://xxxx.ngrok-free.dev  # your public URL, NO trailing space/slash
VALIDATE_TWILIO_SIGNATURE=false       # set true in production

# ---- OTP ----
OTP_TTL_SECONDS=300                   # code lifetime (5 min)
OTP_SESSION_TTL_SECONDS=1800          # verified session (30 min)
OTP_DEV_MODE=true                     # true = print code to console; false = email it
SMTP_HOST=                            # fill these to email codes (dev_mode=false)
SMTP_PORT=587
SMTP_USER=
SMTP_PASS=
SMTP_FROM=hr-bot@acme.example
```

> **Two gotchas that bit us:** (1) no space after `=` — `PUBLIC_BASE_URL= https://...`
> makes the value start with a space and breaks URLs. (2) The ngrok free URL **changes
> every restart** — update `PUBLIC_BASE_URL` *and* the Twilio webhook each time.

---

## 8. Running and testing locally

You can verify everything **without a phone** first.

**RAG only** (needs a valid `GROQ_API_KEY`):

```bash
python test_rag_claude.py
```

**Full assistant flow** — greeting, policy, OTP challenge, leave, salary slip, profile —
all simulated:

```bash
python test_whatsapp_assistant.py
```

This test even reads the dev-mode OTP via `auth.peek_code()` so it can complete the
verification automatically and show the gated answers. HRMS intents work even without a
Groq key; only policy answers need the key.

---

## 9. Going live on WhatsApp (Twilio + ngrok)

You need **two terminals running at once**.

**Terminal 1 — the bot:**

```bash
cd C:\Users\ITW\Enterprise-RAG
python -m uvicorn whatsapp_bot.app:app --host 0.0.0.0 --port 8000
```
Wait for `WhatsApp HR assistant ready.` and `Uvicorn running on http://0.0.0.0:8000`.

**Terminal 2 — the public tunnel (ngrok):**

```bash
ngrok http 8000
```
Copy the `https://....ngrok-free.dev` forwarding URL.
*(If `ngrok` is "unrecognized", it's not on PATH — `cd` into its folder first, or call it
by full path. Install once with `winget install ngrok.ngrok`. First run needs
`ngrok config add-authtoken <token>` from the ngrok dashboard.)*

**Wire it up:**

1. Put the ngrok URL in `api/.env` → `PUBLIC_BASE_URL=https://....ngrok-free.dev`
   (no trailing slash), then **restart Terminal 1** (uvicorn doesn't auto-reload).
2. Twilio Console → **Messaging → Try it out → WhatsApp sandbox**:
   - Note the sandbox number (`+1 415 523 8886`) and the `join <phrase>`.
   - From your phone (the number registered in `mock_hrms.py`), WhatsApp that number and
     send `join <phrase>`.
   - In **Sandbox settings → "When a message comes in"**, paste
     `https://....ngrok-free.dev/whatsapp`, method **HTTP POST**, **Save**.

**Test from your phone:**

- *"Hi"* → menu
- *"What is the maternity leave policy?"* → RAG answer
- *"How many paid leaves do I have left?"* → asks for OTP → read the code in **Terminal 1**
  (dev mode) → reply with it → leave balance
- *"Send my salary slip for May"* → receives the PDF

---

## 10. How one message flows through the system

Tracing *"How many paid leaves do I have left?"* end to end:

1. **WhatsApp → Twilio → `POST /whatsapp`** with `From=whatsapp:+919876543210`,
   `Body="How many paid leaves do I have left?"`.
2. **Identify:** `hrms.get_employee_by_whatsapp(From)` → `EMP1001` (Abhishek). Unknown
   numbers get a "not registered" reply.
3. **Orchestrator** classifies the intent (Groq) → `leave_balance` (a **sensitive**
   intent).
4. **OTP gate:** not verified yet → `start_challenge` emails (or, in dev, prints) a code;
   bot replies "I sent a code…". The original question is remembered.
5. Employee replies **"482913"** → still a pending challenge → `verify` succeeds → session
   opens → the **remembered** leave-balance request is re-run.
6. **HRMS lookup** returns the numbers; orchestrator formats a friendly message.
7. **Webhook** wraps it in TwiML → Twilio → WhatsApp. Done.

For a salary slip, step 6 instead calls `generate_salary_slip(...)`, and the webhook adds
`<Media>PUBLIC_BASE_URL/slips/EMP1001_May_2026.pdf</Media>` so Twilio fetches and attaches
the PDF.

---

## 11. Troubleshooting

| Symptom | Cause | Fix |
|--------|-------|-----|
| `'uvicorn' is not recognized` | Tool not on PATH | Use `python -m uvicorn ...` |
| `'ngrok' is not recognized` | Not installed / not on PATH | `winget install ngrok.ngrok`, reopen terminal; or `cd` into ngrok's folder and run it there |
| `charmap codec can't encode` on Windows | Console is cp1252, code prints emoji | `set PYTHONUTF8=1` then re-run |
| Every RAG answer is "An error occurred" | Bad/empty LLM key, or billing | Check `GROQ_API_KEY`; watch the server log for the real error |
| `credit balance is too low` (HTTP 400) | The old Anthropic key had no credit | We switched to Groq; ensure `MODEL_TYPE=groq` |
| Bot says "your number isn't registered" | Phone in `mock_hrms.py` ≠ your WhatsApp number | Set the employee's `whatsapp="+<your number>"` and restart |
| PDF not attached, only a text note | `PUBLIC_BASE_URL` empty/wrong | Set it to your ngrok https URL (no trailing space), restart |
| No reply at all | Stale ngrok URL / wrong webhook / wrong path | Update Twilio webhook to the current `https://.../whatsapp`; watch Terminal 1 for the incoming request; check Twilio Console → Monitor → Logs → Errors |
| Changes not taking effect | uvicorn doesn't auto-reload | Restart Terminal 1 (or run with `--reload` in dev) |

---

## 12. Security & production hardening

- **Rotate any secret that's ever been shared or committed.** The original repo had a
  real Anthropic key in `api/.env`; treat such keys as compromised.
- **Turn on `VALIDATE_TWILIO_SIGNATURE=true`** once `PUBLIC_BASE_URL` is stable so only
  genuine Twilio requests are accepted.
- **Don't serve salary PDFs from a plain public folder in production** — use signed,
  expiring URLs, and delete slips after delivery.
- **Move OTP/session storage to Redis** and add **per-number rate limiting** to stop OTP
  spamming/brute force.
- **Use real email (SMTP) for OTP** in production; never leave `OTP_DEV_MODE=true`.
- **Log carefully** — never log full questions, codes, or PII in the clear.

---

## 13. Extending the project

- **Real HRMS (Zoho People, etc.):** create `hrms/zoho_hrms.py` implementing the same
  four methods (`get_employee_by_whatsapp`, `get_employee`, `get_leave_balance`,
  `get_salary_structure`) against the real API; swap it in `get_hrms()`.
- **Real OTP email:** set `OTP_DEV_MODE=false` and fill the `SMTP_*` vars (e.g. Gmail App
  Password, SendGrid, AWS SES).
- **Official WhatsApp (Meta Cloud API):** replace the Twilio webhook with Meta's webhook
  format; the orchestrator/HRMS/RAG stay the same.
- **More intents:** add an enum value + a handler in the orchestrator (e.g. apply for
  leave, raise a ticket, update bank details).
- **Better retrieval:** larger/clean documents, tuned `TOP_K`, a re-ranker, or hybrid
  (keyword + vector) search.
- **Deploy to the cloud:** containerise with Docker and run on AWS/GCP/Azure; then
  `PUBLIC_BASE_URL` becomes your real domain and you drop ngrok.

---

## 14. Command cheat sheet

```bash
# --- setup ---
python -m venv .venv && .venv\Scripts\activate
python -m pip install -r requirements.txt

# --- build the knowledge base (run after changing docs) ---
python rag/ingest.py --data_path data/hr

# --- local tests (no phone needed) ---
python test_rag_claude.py             # RAG only
python test_whatsapp_assistant.py     # full flow incl. OTP

# --- run the WhatsApp service (Terminal 1) ---
python -m uvicorn whatsapp_bot.app:app --host 0.0.0.0 --port 8000

# --- expose it publicly (Terminal 2) ---
ngrok http 8000
# then: set PUBLIC_BASE_URL in api/.env, restart Terminal 1,
#       set Twilio webhook to  https://<ngrok>/whatsapp  (HTTP POST)

# --- Windows: if console errors on emoji ---
set PYTHONUTF8=1
```

---

## 15. Deep code walkthrough — every file, line by line

This section opens each file and explains the actual code: what every class/function
does, why it's written that way, and the non-obvious lines. Read it with the file open
side-by-side.

### 15.1 `rag/ingest.py` — building the knowledge base

**Purpose:** turn raw documents into a searchable FAISS index. Run once (and again
whenever the documents change).

**Imports & loader map.** At the top it maps file extensions to LangChain loaders:

```python
SUPPORTED_LOADERS = {
    ".pdf": PyPDFLoader, ".txt": TextLoader, ".csv": CSVLoader,
    ".md": UnstructuredMarkdownLoader, ".docx": UnstructuredWordDocumentLoader, ...
}
```
*Why a map:* a single `_load_single_document` can dispatch to the right loader by
extension, so adding a new format is one line.

**`DocumentIngestor.__init__`** stores chunking params and builds the embedding model:

```python
self.embeddings = HuggingFaceEmbeddings(
    model_name=embedding_model,                 # all-MiniLM-L6-v2
    model_kwargs={"device": "cpu"},             # no GPU needed
    encode_kwargs={"normalize_embeddings": True} # unit vectors -> cosine similarity
)
```
*Why `normalize_embeddings=True`:* with unit-length vectors, similarity becomes a clean
cosine comparison — important for consistent retrieval scores.

**`load_documents`** walks `data/hr/` (recursively by default), calls
`_load_single_document` on each file, and concatenates the results.
**`_load_single_document`** loads a file and **stamps metadata** onto every page:

```python
doc.metadata.update({"source": file_path, "file_name": ..., "file_type": ...,
                     "file_size": ..., "load_timestamp": ...})
```
*Why:* `source` is what lets the bot cite where an answer came from.

**`chunk_documents`** is the most important RAG step:

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=100,
    separators=["\n\n", "\n", ". ", ", ", " ", ""],  # try to split on natural boundaries
    add_start_index=True,
)
```
*Why "recursive":* it tries to split on paragraph breaks first, then lines, then
sentences, then words — so chunks stay semantically whole instead of cutting mid-sentence.
Each chunk also gets a `chunk_id` and `chunk_size` in metadata.

**`create_vectorstore`** → `FAISS.from_documents(chunks, self.embeddings)` embeds every
chunk and builds the index. **`save_vectorstore`** writes `index.faiss` + `index.pkl`.
**`run_pipeline`** ties the five steps together with progress prints and stats.

> **Mental model:** ingestion = "read the books, cut them into index cards, and file the
> cards by meaning so you can pull the right few cards in milliseconds later."

### 15.2 `rag/retriever.py` — searching the index

**Purpose:** load the saved index and find the most relevant chunks for a query.

**`load_vectorstore`** reads the FAISS files with
`allow_dangerous_deserialization=True` — required because FAISS stores the chunk objects
in a pickle, and LangChain makes you opt in to unpickling. *Safe here* because **you**
created the file; never load an untrusted index this way.

**`retrieve`** is the core:

```python
docs = self.vectorstore.similarity_search(query, k=top_k)
results = [{"content": d.page_content, "metadata": d.metadata,
            "relevance_score": None} for d in docs]
```
It returns plain dicts (not `Document` objects). *Remember this* — it's exactly the type
mismatch the generator has to bridge (see 15.3). There's also a
`similarity_search_with_relevance_scores` branch when you pass a `score_threshold`, to
drop weak matches.

**`retrieve_with_context`** formats the hits into a single context string with
`[Document n]` headers — handy for callers that want ready-to-prompt text.

### 15.3 `rag/generator.py` — RAG + the LLM (the brain of the answer)

**Purpose:** take a question, retrieve context, prompt the LLM, and return a clean answer
with sources and quality signals. This is the biggest, most important RAG file.

**Pydantic models** `SourceDocument` and `RAGResponse` define the structured output
(answer, confidence, sources, timing). *Why Pydantic:* validated, typed responses instead
of loose dicts.

**`PromptInjectionDetector`** scans the user's text for attack patterns ("ignore previous
instructions", "show me the password", excessive special characters, over-length) and can
`sanitize` it (collapse whitespace, truncate, strip control chars). *Why:* users can try
to hijack the prompt; this is a first line of defence.

**`ContextQualityGuard.check_context_quality`** scores the retrieved context (enough docs?
too short? empty?) and decides if it's *sufficient* to answer. *Why:* if retrieval found
nothing useful, it's better to say "I don't know" than to let the model guess.

**`_initialize_llm`** is the provider switch — the heart of vendor-independence:

```python
if self.model_type == "groq":
    from langchain_groq import ChatGroq
    llm = ChatGroq(model=self.model_name, temperature=self.temperature,
                   max_tokens=self.max_tokens, timeout=..., max_retries=...)
```
There are parallel branches for `ollama`, `huggingface`, `openai`, and `anthropic`.
*Why:* changing `MODEL_TYPE` in `.env` swaps the whole LLM with zero code changes.

**`_create_rag_chain`** builds the LangChain pipeline (LCEL):

```python
chain = (
    {
        "context": itemgetter("question") | RunnableLambda(self._retrieve_and_format)
                                           | RunnableLambda(format_documents),
        "question": itemgetter("question") | RunnableLambda(self._sanitize_question),
    }
    | prompt | self.llm | RunnableLambda(self._parse_and_validate_response)
)
```
Read it as a flow: the input `{"question": "..."}` fans out into two branches that build
**context** and **question**, those fill the **prompt**, the **LLM** answers, and the
result is **parsed/validated**.
**The critical `itemgetter("question")`:** a dict literal in LCEL becomes a
`RunnableParallel` that hands the *entire input dict* to each branch. Without
`itemgetter`, `_retrieve_and_format` would receive `{"question": "..."}` (a dict) and
crash with *"expected string... got 'dict'"*. `itemgetter` extracts the string first.
**This was bug #1 we fixed.**

**`_retrieve_and_format`** runs retrieval and then converts dicts → `Document`s:

```python
raw_results = self.retriever.retrieve(question, self.top_k)
documents = []
for r in raw_results:
    metadata = dict(r.get("metadata") or {})
    if r.get("relevance_score") is not None:
        metadata.setdefault("relevance_score", r["relevance_score"])
    documents.append(Document(page_content=r.get("content", ""), metadata=metadata))
```
*Why:* the retriever returns dicts but the rest of the pipeline calls `.page_content` /
`.metadata`. **This was bug #2 we fixed** — bridging the type boundary in one place.

**`_parse_and_validate_response`** normalises whatever the LLM returns (a chat
`AIMessage`, a list of content blocks, or a dict) into a plain string, detects the
"I don't have enough information" case, and computes a confidence score and hallucination
flag.

**`generate_async` / `generate`:** `generate_async` is the real implementation (injection
check → run chain with a timeout → attach sources → build `RAGResponse`). `generate` is a
**sync wrapper** that runs the async version in a worker thread with its own event loop —
so you can call it from sync code (like the orchestrator) regardless of whether an event
loop is already running. *Why the thread:* avoids "event loop already running" errors.

### 15.4 `hrms/mock_hrms.py` — the employee database stand-in

**`Employee` dataclass** holds one person's record: ids, `whatsapp`, contact, plus two
nested dicts — `leave_balance` (per type: entitled/used/this_month_used) and `salary`
(earnings/deductions). Helper methods compute derived values:

```python
def net_pay(self):  # gross - deductions
    return round(self.gross_pay() - self.total_deductions(), 2)
```
*Why methods, not stored totals:* totals are always consistent with the parts — change a
deduction and net pay updates automatically.

**`normalize_phone`** strips `whatsapp:`, spaces, and punctuation to `+<digits>`:

```python
if number.lower().startswith("whatsapp:"): number = number[len("whatsapp:"):]
digits = re.sub(r"[^\d]", "", number)
return "+" + digits if digits else ""
```
*Why:* Twilio sends `whatsapp:+91 90099 26851`; storage has `+919876543210`. You must
canonicalise before comparing or the lookup silently fails.

**`_match_leave_type`** maps casual phrasing ("annual", "vacation", "medical") onto the
stored keys (`paid`/`sick`/`casual`) via an alias table. *Why:* employees don't use your
internal field names.

**`MockHRMS`** indexes employees two ways in `__init__` — `_by_id` and `_by_phone` (using
`normalize_phone`) — so both lookups are O(1). It exposes the four-method interface
(`get_employee_by_whatsapp`, `get_employee`, `get_leave_balance`, `get_salary_structure`).
**`get_hrms()`** returns a process-wide singleton so the app shares one instance.

> **The swap point:** to use a real HRMS, write a class with these same four methods and
> return the same shapes; change `get_hrms()` to return it. Nothing else changes.

### 15.5 `hrms/salary_slip.py` — PDF generation

**`generate_salary_slip(employee, month, year, out_dir)`** builds a one-page A4 PDF and
returns its path. Key parts:

- **`_money`** formats numbers with **Indian digit grouping** (`Rs. 1,23,456.00`) via a
  regex on the integer part. *Why:* locale-correct currency display.
- **`_SlipPDF(FPDF)`** subclasses fpdf2 to add a repeating **header** (company name) and
  **footer** ("system-generated… no signature").
- The body draws a title band, a two-column employee-details block, then an
  **earnings/deductions table** built row by row, and finally a highlighted **Net Pay**
  bar. Totals are recomputed from the data, not trusted from elsewhere.
- **`safe_filename`** sanitises `EMP1001_May_2026.pdf` so it's URL- and filesystem-safe
  (this filename later becomes part of the public `/slips/...` URL).

*Why return a path (not bytes):* the WhatsApp layer needs a real file on disk to expose
over HTTP so Twilio can fetch it.

### 15.6 `assistant/orchestrator.py` — the router (the real brain)

**Purpose:** decide what each message means and dispatch it; enforce the OTP gate.

**`AssistantReply` dataclass** — the return type: `text` plus optional `pdf_path`.

**`_CLASSIFIER_SYSTEM`** is the prompt that makes a small Groq model output strict JSON
like `{"intent": "...", "leave_type": ..., "month": ..., "year": ...}`.

**`classify`** calls Groq with `response_format={"type": "json_object"}` (forces valid
JSON), validates the intent against `VALID_INTENTS`, and **backfills** month/year from the
text if the model missed them. If Groq errors or no key is set, it falls back to
**`_keyword_intent`** — a regex router. *Why both:* LLM routing is flexible; the keyword
fallback guarantees the bot still works offline/keyless.

**`_keyword_intent`** distinguishes *personal* ("my/I/me") from *general* phrasing so
*"how many paid leaves do **I** have left"* → `leave_balance` but *"how many leaves do
**employees** get"* → `policy_question`. *Why that distinction matters:* the same words
("leave", "how many") mean different things depending on who they're about.

**`handle`** is the entry point. Its first check is the OTP conversation:

```python
if self.auth is not None and self.auth.has_pending(sid):
    return self._handle_pending_otp(employee, message, sid)
return self._route(employee, message, sid)
```
*Why first:* if a code was requested, the next message is probably the code — handle that
before re-classifying.

**`_route`** classifies, then enforces the **gate**:

```python
if self.auth and intent in SENSITIVE_INTENTS and not self.auth.is_verified(sid):
    dest = self.auth.start_challenge(employee, pending_message=message)
    return AssistantReply("🔐 ... I've sent a code to your registered email (...)")
```
Note `pending_message=message`: the original request is **remembered** so it can be
auto-answered after verification. If verified (or intent is public), it dispatches to the
right handler.

**`_handle_pending_otp`** runs the verification sub-conversation: supports `cancel` and
`resend`, extracts the code, calls `auth.verify`, and on success **re-runs the pending
request** via `_route` so the user immediately gets what they originally asked for. It
returns tailored messages for wrong/expired/too-many-attempts.

**The handlers:** `_policy_answer` calls the RAG generator and appends `_Source: ..._`;
`_leave_text` formats the HRMS balance; `_salary_slip` generates the PDF and returns a
reply carrying `pdf_path`; `_profile_text` / `_help_text` are static formatters.

### 15.7 `assistant/auth.py` — OTP & sessions

**Purpose:** prove identity before sensitive data; remember verified users for a while.

**`_hash_code`** stores a **salted SHA-256** of the code, never the plaintext (except a
dev copy for testing). **`mask_email`** turns `abhishek.sharma@x` into `a*************a@x`
for display.

**`_Challenge` dataclass** holds one pending verification: `code_hash`, `salt`,
`expires_at`, `attempts_left`, and the `pending_message` to re-run.

**`AuthManager`** keeps three dicts: `_challenges` (active codes), `_sessions`
(verified-until timestamps), `_dev_codes` (plaintext, dev only). Key methods:

- **`is_verified(sid)`** — true if a session exists and hasn't expired (expired ones are
  purged on read).
- **`start_challenge(employee, pending_message)`** — generate a random 6-digit code, store
  its hash with a 5-min expiry and 3 attempts, then `_deliver` it; returns the masked
  email.
- **`verify(sid, code)`** — constant-time compare (`hmac.compare_digest`); on success opens
  a 30-min session and clears the challenge; on failure decrements attempts and reports
  `wrong:N` / `expired` / `too_many_attempts`.
- **`_deliver`** — in **dev mode** prints the code to the console; otherwise emails it via
  SMTP (`starttls` + login). Falls back to console if SMTP fails so you're never stuck.
- **`peek_code`** — dev-only helper so the automated test can read the code.

*Why salted hash + constant-time compare:* even though it's in memory, this is the correct
pattern — it won't leak codes in logs/dumps and resists timing attacks.

### 15.8 `whatsapp_bot/app.py` — the WhatsApp front door

**Purpose:** receive Twilio webhooks, run the assistant, reply in TwiML, serve PDFs.

**Path bootstrap & env:** it inserts the project root on `sys.path` and
`load_dotenv(ROOT/"api"/.env")` so it runs correctly as `uvicorn whatsapp_bot.app:app`.

**`lifespan`** builds the heavy objects **once at startup** — retriever, generator, HRMS,
`AuthManager`, and the `Assistant` — and stashes them in `state`. *Why:* loading the
embedding model takes seconds; you don't want that per request.

**Static mount** `app.mount("/slips", StaticFiles(directory=SLIPS_DIR))` exposes generated
PDFs at `PUBLIC_BASE_URL/slips/<file>` so Twilio can download them.

**`_twiml`** builds Twilio's XML reply; if a `media_url` is present it attaches the PDF:

```python
resp = MessagingResponse(); msg = resp.message(text)
if media_url: msg.media(media_url)
return Response(content=str(resp), media_type="application/xml")
```

**`/whatsapp` handler** is the whole request cycle:

1. *(optional)* validate the Twilio signature (`VALIDATE_TWILIO_SIGNATURE=true`).
2. `employee = hrms.get_employee_by_whatsapp(From)` — unknown numbers get a "not
   registered" reply (and we show the normalised number so you can fix the mapping).
3. `reply = assistant.handle(employee, Body)` — all the brains run here.
4. If `reply.pdf_path` and `PUBLIC_BASE_URL` is set, build the media URL; otherwise append
   a note that PDFs need `PUBLIC_BASE_URL`.
5. Return TwiML.

*Why `From`/`Body` as `Form(...)`:* Twilio posts `application/x-www-form-urlencoded`, and
FastAPI maps those fields to function parameters automatically.

---

## 16. Restarting after a long break — the startup guide

Came back weeks later and want it working again? Here's exactly what to do and **why**.

### 16.1 What survives a break vs what doesn't

| Survives (on disk) | Does NOT survive (must redo) |
|--------------------|------------------------------|
| Your code, `requirements.txt`, `api/.env` | The **running** uvicorn process (restart it) |
| The `vectorstore/` index | The **ngrok tunnel + its URL** (new URL each run) |
| `data/hr/` documents, generated PDFs | In-memory **OTP sessions** (everyone re-verifies — expected) |
| Your Groq key (unless it expired/was rotated) | The **Twilio webhook** still points at the *old, dead* ngrok URL |

**Takeaway:** the *code and data* are fine; what you must redo is **start the processes**
and **re-link the public URL** (ngrok → `.env` → Twilio).

### 16.2 The reactivation checklist (in order)

```bash
# 0) Go to the project
cd C:\Users\ITW\Enterprise-RAG

# 1) (if you used a venv) re-activate it
.venv\Scripts\activate

# 2) Make sure dependencies are still installed (fast if nothing changed)
python -m pip install -r requirements.txt

# 3) Sanity-check the whole pipeline WITHOUT a phone first
python test_whatsapp_assistant.py
```

If step 3 prints the greeting, a policy answer, the OTP flow, and a salary slip, your
code + index + Groq key are all healthy. If it fails, jump to 16.4.

```bash
# 4) Start the bot (Terminal 1) — leave it running
python -m uvicorn whatsapp_bot.app:app --host 0.0.0.0 --port 8000

# 5) Start the tunnel (Terminal 2) — leave it running
ngrok http 8000
#   -> copy the new https URL, e.g. https://abcd-xx.ngrok-free.dev
```

```ini
# 6) Put the NEW ngrok URL into api/.env (no trailing space/slash), then RESTART Terminal 1
PUBLIC_BASE_URL=https://abcd-xx.ngrok-free.dev
```

**7) Re-point Twilio** (the old webhook URL is dead): Twilio Console → Messaging → Try it
out → WhatsApp sandbox → **Sandbox settings** → "When a message comes in" →
`https://abcd-xx.ngrok-free.dev/whatsapp` (HTTP POST) → Save.

**8) Re-join the sandbox from your phone** if it's been idle ~72h+: WhatsApp the sandbox
number and send `join <phrase>` again (Twilio sandboxes expire after inactivity).

**9) Test from your phone:** send "Hi", then a policy question, then "leaves", etc.

### 16.3 When do I need to rebuild the vector store?

Only if your **documents changed** (added/edited/removed files in `data/hr/`) or you
**changed `EMBEDDING_MODEL`**. Then:

```bash
python rag/ingest.py --data_path data/hr
```
Otherwise the existing `vectorstore/` is reused as-is — no rebuild needed just because
time passed.

### 16.4 Quick health checks if something's off

```bash
# Is the bot serving? (in a 3rd terminal, or a browser)
curl http://localhost:8000/health
#   -> {"status":"ok","registered_employees":2}

# Is my Groq key still valid? (policy answers fail if not)
python test_rag_claude.py
#   -> real answers = key OK; "An error occurred" = check the server log / key

# Does my number still map to an employee?
python -c "from hrms import get_hrms; print(get_hrms().get_employee_by_whatsapp('+919876543210'))"
#   -> prints the Employee = good; None = fix the whatsapp field in mock_hrms.py
```

### 16.5 The 60-second "it just works again" version

1. `cd` to project, activate venv.
2. Terminal 1: `python -m uvicorn whatsapp_bot.app:app --host 0.0.0.0 --port 8000`
3. Terminal 2: `ngrok http 8000` → copy URL.
4. Paste URL into `PUBLIC_BASE_URL` in `api/.env`, restart Terminal 1.
5. Update Twilio "When a message comes in" → `<url>/whatsapp`.
6. `join <phrase>` from your phone if the sandbox lapsed.
7. Message the bot.

> **Why this dance every time:** ngrok's free URL is temporary, so the public address
> changes on each restart, and three places must agree on it: **ngrok** (creates it),
> **`.env` / the bot** (builds PDF links with it), and **Twilio** (sends messages to it).
> A paid ngrok static domain — or a real cloud deployment with a fixed domain — removes
> this entirely (see §13).

---

*Built with: Python, LangChain, FAISS, sentence-transformers, Groq, FastAPI, Twilio,
fpdf2. RAG for policies, HRMS lookups for live data, PDF generation for slips, OTP for
security — all on WhatsApp.*
