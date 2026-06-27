<h1 align="center">🤖 WhatsApp HR Assistant — RAG + HRMS + OTP</h1>

<p align="center">
  <b>Your company's HR department, in a WhatsApp chat.</b><br>
  Employees ask policy questions, check live leave balances, and get salary-slip PDFs —
  securely, from their own phone. Powered by a free, fast <b>Groq</b> LLM.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/LLM-Groq-orange.svg" alt="Groq">
  <img src="https://img.shields.io/badge/RAG-FAISS%20%2B%20LangChain-green.svg" alt="RAG">
  <img src="https://img.shields.io/badge/WhatsApp-Twilio-25D366.svg" alt="Twilio WhatsApp">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey.svg" alt="License: MIT">
  <a href="https://github.com/Abhiinnovates/whatsapp-hr-assistant/stargazers">
    <img src="https://img.shields.io/github/stars/Abhiinnovates/whatsapp-hr-assistant?style=social" alt="GitHub stars">
  </a>
</p>

---

> ⭐ **If this project helps you, please star it** — it genuinely helps others discover it.

<!-- Record a 30s demo (see demo.md) and drop the GIF here — it's the #1 driver of stars:
<p align="center"><img src="assets/demo.gif" alt="Demo" width="320"></p>
-->

## What it does

- 📄 **Answers HR policy questions** from your documents (RAG over a FAISS vector store) — grounded, with sources, no hallucinated policies.
- 🗓️ **Reports live employee data** from an HRMS (e.g. *"How many paid leaves do I have left this month?"*).
- 🧾 **Generates a salary-slip PDF** on demand and sends it back on WhatsApp.
- 🔐 **Verifies identity with an OTP** (emailed code) before sharing anything personal.
- 🤖 **Routes intelligently** — a fast Groq model decides whether each message is a policy question, an HRMS lookup, or a salary-slip request.

The LLM is **Groq** (free tier, very fast). The HRMS is a **mock** module today, behind a
small interface so it can be swapped for a real backend (e.g. Zoho People) later.

> 📖 **New here?** [`Project_Guide.md`](Project_Guide.md) is a deep, build-it-from-scratch
> walkthrough (every file explained + a restart guide). 🎬 [`demo.md`](demo.md) is the
> script for recording the demo GIF.

---

## Architecture

```
WhatsApp  --Twilio webhook-->  whatsapp_bot/app.py
                                     |  (identify employee by WhatsApp number)
                                     v
                          assistant/orchestrator.py  -- Groq intent routing
                              |            |            |
                 policy <-----+            |            +----> salary_slip
                 (RAG)                     v                   (hrms/salary_slip.py -> PDF)
            rag/retriever.py        leave_balance / profile
            rag/generator.py        (hrms/mock_hrms.py)
            (FAISS + Groq LLM)
```

| Path | Role |
|------|------|
| `rag/ingest.py` | Load & chunk HR docs -> FAISS vector store |
| `rag/retriever.py` | Similarity search over the vector store |
| `rag/generator.py` | RAG answer generation (Groq / Anthropic / Ollama / OpenAI) |
| `hrms/mock_hrms.py` | Mock employee directory, leave balances, salary structure |
| `hrms/salary_slip.py` | Salary-slip PDF rendering (fpdf2) |
| `assistant/orchestrator.py` | Intent routing + dispatch |
| `whatsapp_bot/app.py` | Twilio WhatsApp webhook (FastAPI) |
| `api/app.py` | Original production REST API (optional, not needed for WhatsApp) |

---

## 1. Setup

```bash
pip install -r requirements.txt
```

Put your keys in **`api/.env`**:

```ini
MODEL_TYPE=groq
MODEL_NAME=llama-3.3-70b-versatile
GROQ_API_KEY=gsk_...           # free key from https://console.groq.com/keys

# Twilio WhatsApp sandbox (console.twilio.com -> Messaging -> Try it out -> WhatsApp)
TWILIO_ACCOUNT_SID=AC...
TWILIO_AUTH_TOKEN=...
TWILIO_WHATSAPP_FROM=whatsapp:+14155238886
PUBLIC_BASE_URL=               # your public https URL (e.g. ngrok) - needed to send PDFs
```

> WARNING: the old `ANTHROPIC_API_KEY` that was committed here should be treated as compromised - rotate/disable it.

## 2. Build the vector store (once, or whenever docs change)

```bash
python rag/ingest.py --data_path data/hr
```

## 3. Register employees

Edit the sample employees in `hrms/mock_hrms.py`. **Set the `whatsapp` field to your own
number** (with country code, e.g. `+919876543210`) so the bot recognises you.

## 4. Test locally (no WhatsApp needed)

```bash
python test_whatsapp_assistant.py   # simulates WhatsApp messages end-to-end
python test_rag_claude.py           # RAG-only check (name is historical; uses Groq now)
```

## 5. Run the WhatsApp service

```bash
uvicorn whatsapp_bot.app:app --host 0.0.0.0 --port 8000
```

Expose it publicly and point Twilio at it:

```bash
ngrok http 8000
```

- Copy the `https://....ngrok-free.app` URL into **`PUBLIC_BASE_URL`** in `api/.env` (so Twilio can fetch salary-slip PDFs), then restart uvicorn.
- In the **Twilio WhatsApp Sandbox** settings, set **"When a message comes in"** to
  `https://<your-ngrok>/whatsapp` with method **HTTP POST**.
- Join the sandbox from your phone (send the `join <word>` code Twilio shows you).
- Message the sandbox number - try *"Hi"*, *"How many paid leaves do I have left?"*,
  *"Send my salary slip for May"*, *"What is the maternity leave policy?"*.

---

## Swapping the mock HRMS for a real one (e.g. Zoho People)

`hrms/mock_hrms.py` exposes a small interface used by the rest of the app:

- `get_employee_by_whatsapp(number)`
- `get_employee(employee_id)`
- `get_leave_balance(employee_id, leave_type=None)`
- `get_salary_structure(employee_id)`

Implement those same methods against the real API and return the same shapes; nothing
else needs to change.

## OTP verification (2FA)

Public HR policy questions and greetings are answered freely. **Sensitive intents —
leave balance, salary slip, profile — require a one-time code first.** Because the
employee is already messaging from their registered WhatsApp number, the code is sent
to a *second* registered channel (their **email** in the HRMS), proving they control
both the number and the inbox.

Flow on WhatsApp:

```
You:  How many paid leaves do I have left?
Bot:  🔐 I've sent a 6-digit code to your registered email (a****a@acme.example).
      Please reply with the code to continue.
You:  254642
Bot:  ✅ Verified! Here you go:
      🗓️ Leave balance ... (the original question is answered automatically)
```

- A verified session lasts `OTP_SESSION_TTL_SECONDS` (default 30 min) — no re-prompting
  every message. Codes expire after `OTP_TTL_SECONDS` (default 5 min) and allow 3 attempts.
- Commands during a challenge: **resend** (new code) and **cancel** (abort).
- **Dev mode** (`OTP_DEV_MODE=true`, the default) prints the code to the server console
  so you can test without email. For production set `OTP_DEV_MODE=false` and configure
  the `SMTP_*` vars in `api/.env`.

## Security notes

- Set `VALIDATE_TWILIO_SIGNATURE=true` in `api/.env` to enforce Twilio request signing
  (recommended once `PUBLIC_BASE_URL` is stable).
- Generated salary slips are served from `/slips/...`. In production, put them behind
  signed, expiring URLs rather than a public static mount.
- The OTP/session store is in-memory and single-process (fine for the demo). For real
  deployments back it with Redis and add per-number rate limiting.
