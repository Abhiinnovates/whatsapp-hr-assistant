"""
Assistant orchestrator
======================

Given an identified employee and an inbound message, decide what the employee
wants and produce a reply. Intents:

* ``policy_question`` -> answer from HR policy docs via the RAG generator
* ``leave_balance``   -> live leave balance from the HRMS
* ``salary_slip``     -> generate a salary-slip PDF and return its path
* ``profile``         -> the employee's own profile details
* ``greeting`` / ``help`` / ``unknown`` -> a friendly help message

Routing is done by a fast Groq model returning JSON. If Groq is unavailable or
returns garbage, we fall back to keyword routing so the bot still works.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, List

from hrms.mock_hrms import Employee, MockHRMS, CURRENCY_SYMBOL
from hrms.salary_slip import generate_salary_slip

_MONTHS = {
    m.lower(): i
    for i, m in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"], start=1)
}
_MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

VALID_INTENTS = {
    "policy_question", "leave_balance", "salary_slip", "profile",
    "greeting", "help", "unknown",
}

# Intents that expose personal/PII data and therefore require a verified session.
SENSITIVE_INTENTS = {"leave_balance", "salary_slip", "profile"}


@dataclass
class AssistantReply:
    text: str
    pdf_path: Optional[str] = None  # set when a salary slip was generated


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------

_CLASSIFIER_SYSTEM = """You are an intent classifier for an HR WhatsApp assistant.
Classify the employee's message into ONE intent and extract any details.

Intents:
- policy_question: questions about HR policies (leave rules, maternity, salary date, WFH, notice period, reimbursements, etc.)
- leave_balance: asking how many leaves they have left / remaining / balance
- salary_slip: asking for their salary slip / payslip (possibly for a specific month)
- profile: asking about their own details (designation, department, joining date, employee id)
- greeting: hello/hi/thanks/small talk
- help: asking what the bot can do
- unknown: anything else

Return ONLY a JSON object:
{"intent": "<one of the intents>", "leave_type": "<paid|sick|casual|null>", "month": <1-12 or null>, "year": <YYYY or null>}
"""


def _keyword_intent(text: str) -> dict:
    """Deterministic fallback router."""
    t = text.lower().strip()
    month, year = _extract_month_year(t)
    # First person => the employee is asking about their own records.
    personal = bool(re.search(r"\b(my|i|me|mine|i'?ve|i'?m)\b", t))
    if re.search(r"\b(hi|hello|hey|good morning|good evening|thanks|thank you)\b", t):
        intent = "greeting"
    elif re.search(r"help|what can you do|menu|options|commands", t):
        intent = "help"
    elif re.search(r"salary slip|pay ?slip|payslip", t):
        intent = "salary_slip"
    elif re.search(r"\bbalance\b|remaining|leaves? left|days? left", t) or (
        personal and re.search(r"\bleaves?\b|\b(day )?off\b|holiday", t)
    ):
        # "balance / remaining / leaves left" or first-person leave questions.
        intent = "leave_balance"
    elif personal and re.search(
        r"designation|department|profile|details|joining|employee id", t
    ):
        intent = "profile"
    else:
        # General phrasing ("do employees get", "what is the policy") -> RAG.
        intent = "policy_question"
    leave_type = None
    for lt in ("paid", "annual", "sick", "casual", "medical"):
        if lt in t:
            leave_type = {"annual": "paid", "medical": "sick"}.get(lt, lt)
            break
    return {"intent": intent, "leave_type": leave_type, "month": month, "year": year}


def _extract_code(text: str) -> Optional[str]:
    """Pull a 4-8 digit OTP out of a message like 'my code is 482913'."""
    m = re.search(r"\b(\d{4,8})\b", text)
    return m.group(1) if m else None


def _extract_month_year(text: str):
    month = None
    year = None
    for name, idx in _MONTHS.items():
        if name in text or name[:3] in text:
            month = idx
            break
    m = re.search(r"(20\d{2})", text)
    if m:
        year = int(m.group(1))
    return month, year


class Assistant:
    def __init__(
        self,
        generator,
        hrms: MockHRMS,
        groq_api_key: Optional[str] = None,
        classifier_model: str = "llama-3.1-8b-instant",
        slips_dir: str = "generated_slips",
        auth=None,
    ):
        self.generator = generator
        self.hrms = hrms
        self.slips_dir = slips_dir
        self.classifier_model = classifier_model
        # Optional AuthManager. If None, sensitive intents are NOT gated.
        self.auth = auth
        self._groq = None
        key = groq_api_key or os.getenv("GROQ_API_KEY")
        if key:
            try:
                from groq import Groq
                self._groq = Groq(api_key=key)
            except Exception:
                self._groq = None

    # --- classification --------------------------------------------------

    def classify(self, message: str) -> dict:
        if self._groq is not None:
            try:
                resp = self._groq.chat.completions.create(
                    model=self.classifier_model,
                    messages=[
                        {"role": "system", "content": _CLASSIFIER_SYSTEM},
                        {"role": "user", "content": message},
                    ],
                    temperature=0,
                    max_tokens=120,
                    response_format={"type": "json_object"},
                )
                data = json.loads(resp.choices[0].message.content)
                intent = data.get("intent")
                if intent in VALID_INTENTS:
                    # Backfill month/year from the text if the model missed them.
                    if not data.get("month") or not data.get("year"):
                        km, ky = _extract_month_year(message.lower())
                        data["month"] = data.get("month") or km
                        data["year"] = data.get("year") or ky
                    return data
            except Exception:
                pass
        return _keyword_intent(message)

    # --- main entry ------------------------------------------------------

    def handle(self, employee: Employee, message: str) -> AssistantReply:
        message = (message or "").strip()
        if not message:
            return AssistantReply(self._help_text(employee))

        sid = employee.employee_id

        # --- OTP conversation handling (only if auth is enabled) ---------
        if self.auth is not None and self.auth.has_pending(sid):
            return self._handle_pending_otp(employee, message, sid)

        return self._route(employee, message, sid)

    def _route(self, employee: Employee, message: str, sid: str) -> AssistantReply:
        intent_data = self.classify(message)
        intent = intent_data.get("intent", "policy_question")

        # --- gate sensitive intents behind a verified session -----------
        if (
            self.auth is not None
            and intent in SENSITIVE_INTENTS
            and not self.auth.is_verified(sid)
        ):
            dest = self.auth.start_challenge(employee, pending_message=message)
            return AssistantReply(
                "🔐 For your security I need to verify it's you before sharing "
                f"personal details.\nI've sent a {self.auth.code_length}-digit code "
                f"to your registered email ({dest}).\nPlease reply with the code "
                "to continue. (Type *cancel* to stop.)"
            )

        if intent == "greeting":
            return AssistantReply(
                f"Hi {employee.name.split()[0]}! 👋 I'm your HR assistant. "
                + self._help_text(employee)
            )
        if intent == "help":
            return AssistantReply(self._help_text(employee))
        if intent == "profile":
            return AssistantReply(self._profile_text(employee))
        if intent == "leave_balance":
            return AssistantReply(
                self._leave_text(employee, intent_data.get("leave_type"))
            )
        if intent == "salary_slip":
            return self._salary_slip(employee, intent_data)
        # default + unknown -> treat as a policy question through RAG
        return AssistantReply(self._policy_answer(message))

    def _handle_pending_otp(
        self, employee: Employee, message: str, sid: str
    ) -> AssistantReply:
        lower = message.lower().strip()
        if lower in ("cancel", "stop", "exit"):
            self.auth.logout(sid)
            return AssistantReply("Okay, verification cancelled. "
                                  "Ask me anything when you're ready.")
        if lower in ("resend", "resend code", "new code"):
            dest = self.auth.start_challenge(
                employee, pending_message=self.auth.pop_pending_message(sid)
            )
            return AssistantReply(f"📨 I've sent a new code to {dest}. "
                                  "Please reply with it.")

        code = _extract_code(message)
        if not code:
            return AssistantReply(
                f"Please reply with the {self.auth.code_length}-digit code I sent "
                "to your email. (Type *resend* for a new code or *cancel* to stop.)"
            )

        pending = self.auth.pop_pending_message(sid)
        ok, reason = self.auth.verify(sid, code)
        if ok:
            confirm = "✅ Verified! Here you go:\n\n"
            if pending:
                reply = self._route(employee, pending, sid)
                return AssistantReply(confirm + reply.text, pdf_path=reply.pdf_path)
            return AssistantReply("✅ You're verified. How can I help?")
        if reason == "expired":
            dest = self.auth.start_challenge(employee, pending_message=pending)
            return AssistantReply(f"That code expired. I've sent a fresh one to "
                                  f"{dest} — please reply with it.")
        if reason == "too_many_attempts":
            return AssistantReply("Too many incorrect attempts. Verification cancelled "
                                  "for now — please try again in a little while.")
        if reason.startswith("wrong:"):
            left = reason.split(":", 1)[1]
            return AssistantReply(f"That code doesn't match. {left} attempt(s) left. "
                                  "Please try again (or type *resend*).")
        return AssistantReply("Sorry, I couldn't verify that. Type *resend* for a "
                              "new code or *cancel* to stop.")

    # --- intent handlers -------------------------------------------------

    def _policy_answer(self, message: str) -> str:
        try:
            resp = self.generator.generate(message, return_sources=True)
        except Exception:
            return ("Sorry, I couldn't reach the policy knowledge base right now. "
                    "Please try again in a moment.")
        answer = resp.answer.strip()
        sources = []
        for s in resp.sources[:2]:
            name = os.path.basename(str(s.source)) if s.source else None
            if name and name not in sources:
                sources.append(name)
        if sources:
            answer += "\n\n_Source: " + ", ".join(sources) + "_"
        return answer

    def _leave_text(self, employee: Employee, leave_type: Optional[str]) -> str:
        bal = self.hrms.get_leave_balance(employee.employee_id, leave_type)
        if not bal:
            bal = self.hrms.get_leave_balance(employee.employee_id)  # all types
        if not bal:
            return "I couldn't find any leave records for your account."
        month_name = _MONTH_NAMES[datetime.now().month - 1]
        lines = [f"🗓️ *Leave balance for {employee.name.split()[0]}*"]
        label = {"paid": "Paid/Annual", "sick": "Sick", "casual": "Casual"}
        for ltype, d in bal.items():
            lines.append(
                f"• {label.get(ltype, ltype.title())}: *{d['remaining']}* remaining "
                f"({d['used']} used of {d['entitled']}; {d['this_month_used']} taken in {month_name})"
            )
        return "\n".join(lines)

    def _salary_slip(self, employee: Employee, intent_data: dict) -> AssistantReply:
        now = datetime.now()
        month = intent_data.get("month") or now.month
        year = intent_data.get("year") or now.year
        try:
            month = int(month)
            year = int(year)
        except (TypeError, ValueError):
            month, year = now.month, now.year
        try:
            path = generate_salary_slip(
                employee, month=month, year=year, out_dir=self.slips_dir
            )
        except Exception:
            return AssistantReply(
                "Sorry, I couldn't generate your salary slip right now. "
                "Please try again later."
            )
        net = employee.net_pay()
        text = (
            f"🧾 Here is your salary slip for *{_MONTH_NAMES[month - 1]} {year}*.\n"
            f"Net pay: *{CURRENCY_SYMBOL} {net:,.2f}*"
        )
        return AssistantReply(text, pdf_path=path)

    # --- text helpers ----------------------------------------------------

    def _profile_text(self, e: Employee) -> str:
        return (
            f"👤 *Your profile*\n"
            f"• Name: {e.name}\n"
            f"• Employee ID: {e.employee_id}\n"
            f"• Designation: {e.designation}\n"
            f"• Department: {e.department}\n"
            f"• Date of joining: {e.date_of_joining}\n"
            f"• Email: {e.email}"
        )

    def _help_text(self, e: Optional[Employee] = None) -> str:
        return (
            "Here's what I can help with:\n"
            "• 📄 *HR policies* – e.g. \"How many annual leaves do we get?\"\n"
            "• 🗓️ *Leave balance* – e.g. \"How many paid leaves do I have left?\"\n"
            "• 🧾 *Salary slip* – e.g. \"Send my salary slip for May\"\n"
            "• 👤 *Your profile* – e.g. \"What's my designation?\""
        )
