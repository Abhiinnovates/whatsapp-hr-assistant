"""
Local end-to-end test of the WhatsApp HR assistant — no Twilio required.

Simulates inbound WhatsApp messages from a registered employee and prints the
assistant's replies. Policy questions need a real GROQ_API_KEY in api/.env; the
HRMS intents (leave balance, salary slip, profile, help) work without one.

Usage:
    python test_whatsapp_assistant.py
"""
import logging
import os
import sys
from pathlib import Path

logging.disable(logging.INFO)
ROOT = Path(__file__).parent
sys.path.append(str(ROOT))

# Windows consoles default to cp1252 and choke on emoji; force UTF-8 output.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from dotenv import load_dotenv
load_dotenv(ROOT / "api" / ".env")

from rag.retriever import DocumentRetriever
from rag.generator import ProductionRAGGenerator
from hrms import get_hrms
from assistant import Assistant
from assistant.auth import AuthManager

# ChatGroq needs *some* key string to construct; the call only fails later if invalid.
if not os.getenv("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = "dummy-key-for-construction"
    print("NOTE: GROQ_API_KEY not set — policy answers will error gracefully.\n"
          "      Set it in api/.env to get real RAG answers.\n")

retriever = DocumentRetriever(
    vector_store_path=os.getenv("VECTOR_STORE_PATH", str(ROOT / "vectorstore")),
    embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
    top_k=int(os.getenv("TOP_K", "4")),
)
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
# OTP_DEV_MODE prints codes to console; peek_code() lets this test read them.
auth = AuthManager(dev_mode=True)
assistant = Assistant(generator=generator, hrms=hrms,
                      groq_api_key=os.getenv("GROQ_API_KEY"),
                      slips_dir=str(ROOT / "generated_slips"),
                      auth=auth)

# Pretend these come from employee EMP1001's registered WhatsApp number.
employee = hrms.get_employee_by_whatsapp("+919876543210")
sid = employee.employee_id
print(f"Acting as: {employee.name} ({employee.employee_id})\n")


def send(m):
    print("=" * 70)
    print("👤 Employee:", m)
    reply = assistant.handle(employee, m)
    print("🤖 Bot:", reply.text)
    if reply.pdf_path:
        print(f"   📎 PDF: {reply.pdf_path}")
    print()
    return reply


# 1. Greeting + a public policy question — no verification required.
send("Hi there!")
send("How many days of annual leave do employees get?")  # -> RAG policy

# 2. A sensitive request triggers an OTP challenge.
send("How many paid leaves do I have left this month?")

# 3. Reply with the wrong code, then the right one (read via dev peek_code).
send("000000")  # wrong on purpose
code = auth.peek_code(sid)
print(f"[test] (reading dev OTP for {sid}: {code})\n")
send(code)  # correct -> verifies AND re-runs the pending leave-balance request

# 4. Now in a verified session: another sensitive request needs no new code.
send("Send me my salary slip for May 2026")
send("What's my designation?")
