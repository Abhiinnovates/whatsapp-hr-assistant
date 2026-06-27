"""
WhatsApp HR Assistant (Twilio)
==============================

A FastAPI service that lets employees chat with the HR RAG + HRMS over WhatsApp.

Flow per inbound message:
1. Twilio POSTs the message to ``/whatsapp`` (From = employee's WhatsApp number).
2. We identify the employee by that number via the (mock) HRMS.
3. The Assistant routes the message (policy / leave / salary slip / profile) and
   returns a reply, optionally with a generated salary-slip PDF.
4. We answer with TwiML. If there's a PDF, we attach it as media (served from
   ``/slips/...`` at PUBLIC_BASE_URL so Twilio can fetch it).

Run:
    uvicorn whatsapp_bot.app:app --host 0.0.0.0 --port 8000
Expose with ngrok and point the Twilio sandbox "WHEN A MESSAGE COMES IN" webhook
at  https://<your-ngrok>/whatsapp  (HTTP POST).
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Make the project root importable when run as `uvicorn whatsapp_bot.app:app`.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from fastapi import FastAPI, Form, Request, Response
from fastapi.staticfiles import StaticFiles

load_dotenv(ROOT / "api" / ".env")

from rag.retriever import DocumentRetriever
from rag.generator import ProductionRAGGenerator
from hrms import get_hrms
from hrms.mock_hrms import normalize_phone
from assistant import Assistant
from assistant.auth import AuthManager

from twilio.twiml.messaging_response import MessagingResponse
from twilio.request_validator import RequestValidator

# --- config ---------------------------------------------------------------

SLIPS_DIR = str(ROOT / "generated_slips")
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
VALIDATE_SIGNATURE = os.getenv("VALIDATE_TWILIO_SIGNATURE", "false").lower() == "true"

os.makedirs(SLIPS_DIR, exist_ok=True)

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the RAG stack once at startup (embeddings load takes a few seconds).
    retriever = DocumentRetriever(
        vector_store_path=os.getenv("VECTOR_STORE_PATH", str(ROOT / "vectorstore")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        top_k=int(os.getenv("TOP_K", "4")),
    )
    if not retriever.vectorstore:
        print("WARNING: vector store not found. Run: python rag/ingest.py --data_path data/hr")

    generator = ProductionRAGGenerator(
        retriever=retriever,
        model_type=os.getenv("MODEL_TYPE", "groq"),
        model_name=os.getenv("MODEL_NAME", "llama-3.3-70b-versatile"),
        temperature=float(os.getenv("TEMPERATURE", "0.1")),
        max_tokens=int(os.getenv("MAX_TOKENS", "1024")),
        top_k=int(os.getenv("TOP_K", "4")),
        timeout_seconds=float(os.getenv("TIMEOUT_SECONDS", "60")),
    )
    hrms = get_hrms()
    auth = AuthManager(
        otp_ttl_seconds=int(os.getenv("OTP_TTL_SECONDS", "300")),
        session_ttl_seconds=int(os.getenv("OTP_SESSION_TTL_SECONDS", "1800")),
    )
    state["assistant"] = Assistant(
        generator=generator,
        hrms=hrms,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        slips_dir=SLIPS_DIR,
        auth=auth,
    )
    state["hrms"] = hrms
    print("WhatsApp HR assistant ready.")
    yield
    state.clear()


app = FastAPI(title="WhatsApp HR Assistant", lifespan=lifespan)

# Serve generated salary slips so Twilio can fetch them as media.
app.mount("/slips", StaticFiles(directory=SLIPS_DIR), name="slips")


@app.get("/health")
async def health():
    return {"status": "ok", "registered_employees": len(state.get("hrms").list_employees())
            if state.get("hrms") else 0}


def _twiml(text: str, media_url: str | None = None) -> Response:
    resp = MessagingResponse()
    msg = resp.message(text)
    if media_url:
        msg.media(media_url)
    return Response(content=str(resp), media_type="application/xml")


@app.post("/whatsapp")
async def whatsapp_webhook(
    request: Request,
    From: str = Form(""),
    Body: str = Form(""),
    ProfileName: str = Form(""),
):
    # Optional Twilio signature validation (recommended in production).
    if VALIDATE_SIGNATURE and TWILIO_AUTH_TOKEN:
        validator = RequestValidator(TWILIO_AUTH_TOKEN)
        form = await request.form()
        signature = request.headers.get("X-Twilio-Signature", "")
        if not validator.validate(str(request.url), dict(form), signature):
            return Response(status_code=403, content="Invalid Twilio signature")

    assistant: Assistant = state.get("assistant")
    hrms = state.get("hrms")
    if assistant is None or hrms is None:
        return _twiml("The assistant is starting up. Please try again in a moment.")

    employee = hrms.get_employee_by_whatsapp(From)
    if employee is None:
        return _twiml(
            "👋 Your WhatsApp number isn't registered with HR yet.\n"
            f"(Number seen: {normalize_phone(From)})\n"
            "Please contact HR to link your number, then try again."
        )

    reply = assistant.handle(employee, Body)

    media_url = None
    if reply.pdf_path:
        fname = os.path.basename(reply.pdf_path)
        if PUBLIC_BASE_URL:
            media_url = f"{PUBLIC_BASE_URL}/slips/{fname}"
        else:
            # No public URL configured -> can't attach media; tell the user.
            reply.text += ("\n\n(Note: PDF attachment needs PUBLIC_BASE_URL to be set "
                           "so Twilio can fetch it.)")
    return _twiml(reply.text, media_url)
