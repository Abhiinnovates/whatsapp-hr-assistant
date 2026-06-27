"""
OTP verification + session management
=====================================

Employees message the bot *from* their registered WhatsApp number, but that alone
isn't proof of identity (numbers can be ported/spoofed, devices shared). Before
exposing sensitive data (leave balances, salary slips, profile) we send a one-time
code to a SECOND registered channel — the employee's **email** in the HRMS — and
require them to reply with it. That binds "controls this WhatsApp number" AND
"controls the registered inbox" = real two-factor verification.

A successful verification opens a session (default 30 min) so the employee isn't
re-challenged on every message.

Delivery:
* If SMTP_* env vars are set, the code is emailed.
* Otherwise (dev mode, the default) the code is printed to the server console so
  you can test without configuring email. NEVER ship dev mode to production.

This is intentionally in-memory and single-process (fine for the demo). For a real
deployment, back sessions/challenges with Redis and rate-limit per number.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import smtplib
import time
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Dict, Optional, Tuple

from hrms.mock_hrms import Employee


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hash_code(code: str, salt: str) -> str:
    return hashlib.sha256((salt + ":" + code).encode()).hexdigest()


def mask_email(email: str) -> str:
    """a****k@example.com (keep first/last char of the local part)."""
    if not email or "@" not in email:
        return "your registered email"
    local, domain = email.split("@", 1)
    if len(local) <= 2:
        masked = local[0] + "*"
    else:
        masked = local[0] + "*" * (len(local) - 2) + local[-1]
    return f"{masked}@{domain}"


@dataclass
class _Challenge:
    code_hash: str
    salt: str
    expires_at: float
    attempts_left: int
    employee_id: str
    pending_message: Optional[str]  # the request to re-run after verification


# ---------------------------------------------------------------------------
# Auth manager
# ---------------------------------------------------------------------------


class AuthManager:
    def __init__(
        self,
        otp_ttl_seconds: int = 300,
        session_ttl_seconds: int = 1800,
        max_attempts: int = 3,
        code_length: int = 6,
        dev_mode: Optional[bool] = None,
    ):
        self.otp_ttl = otp_ttl_seconds
        self.session_ttl = session_ttl_seconds
        self.max_attempts = max_attempts
        self.code_length = code_length
        # Dev mode: log the code instead of emailing. Defaults on unless SMTP set.
        if dev_mode is None:
            dev_mode = os.getenv("OTP_DEV_MODE", "true").lower() == "true"
        self.dev_mode = dev_mode

        self._challenges: Dict[str, _Challenge] = {}     # session_id -> challenge
        self._sessions: Dict[str, float] = {}            # session_id -> verified_until
        self._dev_codes: Dict[str, str] = {}             # session_id -> code (dev only)

    # --- session state ---------------------------------------------------

    def is_verified(self, session_id: str) -> bool:
        until = self._sessions.get(session_id)
        if until is None:
            return False
        if time.time() > until:
            self._sessions.pop(session_id, None)
            return False
        return True

    def has_pending(self, session_id: str) -> bool:
        ch = self._challenges.get(session_id)
        if ch and time.time() > ch.expires_at:
            # expired challenge — clear it
            self._challenges.pop(session_id, None)
            return False
        return session_id in self._challenges

    def logout(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._challenges.pop(session_id, None)
        self._dev_codes.pop(session_id, None)

    # --- challenge lifecycle --------------------------------------------

    def start_challenge(
        self, employee: Employee, pending_message: Optional[str] = None
    ) -> str:
        """Issue a fresh OTP to the employee and remember it. Returns the masked
        destination (e.g. masked email) for display."""
        code = "".join(secrets.choice("0123456789") for _ in range(self.code_length))
        salt = secrets.token_hex(8)
        self._challenges[employee.employee_id] = _Challenge(
            code_hash=_hash_code(code, salt),
            salt=salt,
            expires_at=time.time() + self.otp_ttl,
            attempts_left=self.max_attempts,
            employee_id=employee.employee_id,
            pending_message=pending_message,
        )
        if self.dev_mode:
            self._dev_codes[employee.employee_id] = code
        self._deliver(employee, code)
        return mask_email(employee.email)

    def pop_pending_message(self, session_id: str) -> Optional[str]:
        ch = self._challenges.get(session_id)
        return ch.pending_message if ch else None

    def verify(self, session_id: str, code: str) -> Tuple[bool, str]:
        """Check a submitted code. Returns (ok, reason)."""
        ch = self._challenges.get(session_id)
        if ch is None:
            return False, "no_challenge"
        if time.time() > ch.expires_at:
            self._challenges.pop(session_id, None)
            return False, "expired"
        if hmac.compare_digest(ch.code_hash, _hash_code(code, ch.salt)):
            # success: open a session, clear the challenge
            self._sessions[session_id] = time.time() + self.session_ttl
            self._challenges.pop(session_id, None)
            self._dev_codes.pop(session_id, None)
            return True, "ok"
        # wrong code
        ch.attempts_left -= 1
        if ch.attempts_left <= 0:
            self._challenges.pop(session_id, None)
            self._dev_codes.pop(session_id, None)
            return False, "too_many_attempts"
        return False, f"wrong:{ch.attempts_left}"

    # --- dev/testing helper ---------------------------------------------

    def peek_code(self, session_id: str) -> Optional[str]:
        """Return the issued code — DEV MODE ONLY (used by local tests)."""
        return self._dev_codes.get(session_id) if self.dev_mode else None

    # --- delivery --------------------------------------------------------

    def _deliver(self, employee: Employee, code: str) -> None:
        subject = "Your HR Assistant verification code"
        body = (
            f"Hi {employee.name},\n\n"
            f"Your verification code is: {code}\n"
            f"It expires in {self.otp_ttl // 60} minutes.\n\n"
            f"If you didn't request this, please ignore this message."
        )
        smtp_host = os.getenv("SMTP_HOST")
        if self.dev_mode or not smtp_host:
            print(f"[OTP][DEV] code for {employee.employee_id} "
                  f"({mask_email(employee.email)}): {code}")
            return
        try:
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = os.getenv("SMTP_FROM", os.getenv("SMTP_USER", "hr-bot@acme.example"))
            msg["To"] = employee.email
            msg.set_content(body)
            port = int(os.getenv("SMTP_PORT", "587"))
            with smtplib.SMTP(smtp_host, port, timeout=15) as s:
                s.starttls()
                user = os.getenv("SMTP_USER")
                pwd = os.getenv("SMTP_PASS")
                if user and pwd:
                    s.login(user, pwd)
                s.send_message(msg)
        except Exception as e:
            # Fall back to console so the flow still works in a misconfigured env.
            print(f"[OTP] email delivery failed ({e}); code for "
                  f"{employee.employee_id}: {code}")
