"""
Mock HRMS
=========

A small, in-memory stand-in for a real HRMS (e.g. Zoho People). It stores a few
sample employees keyed by their registered WhatsApp number and exposes the live
data the WhatsApp assistant needs: profile, leave balances, and salary structure.

Design notes
------------
* Phone numbers are normalised to E.164 digits (no "whatsapp:" prefix, no spaces)
  so a Twilio "From" like ``whatsapp:+91 98765 43210`` matches the stored number.
* Everything goes through the `MockHRMS` methods. Re-implement those same methods
  against the real Zoho People API later and the rest of the app is unchanged.
* Money is in INR. Adjust `CURRENCY` / amounts for your locale.

To register YOUR number for testing: edit one of the sample employees' ``whatsapp``
field below to your WhatsApp number (with country code), then it will recognise you.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

CURRENCY = "INR"
CURRENCY_SYMBOL = "Rs."


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class Employee:
    employee_id: str
    name: str
    whatsapp: str  # registered WhatsApp number, E.164 e.g. +919876543210
    designation: str
    department: str
    date_of_joining: str  # ISO date
    email: str
    # Leave balances by type. Each: entitled / used / this_month_used (this calendar month).
    leave_balance: Dict[str, Dict[str, int]] = field(default_factory=dict)
    # Monthly salary structure (gross = sum of earnings; net = gross - deductions).
    salary: Dict[str, Dict[str, float]] = field(default_factory=dict)
    bank_account_last4: str = "0000"
    pan: str = "ABCDE1234F"

    # --- derived helpers -------------------------------------------------

    def leave_remaining(self, leave_type: Optional[str] = None) -> Dict[str, int]:
        """Remaining days per leave type (entitled - used). If leave_type given,
        return just that type."""
        out = {}
        for ltype, bal in self.leave_balance.items():
            out[ltype] = bal.get("entitled", 0) - bal.get("used", 0)
        if leave_type:
            key = _match_leave_type(leave_type, out.keys())
            return {key: out[key]} if key else {}
        return out

    def gross_pay(self) -> float:
        return round(sum(self.salary.get("earnings", {}).values()), 2)

    def total_deductions(self) -> float:
        return round(sum(self.salary.get("deductions", {}).values()), 2)

    def net_pay(self) -> float:
        return round(self.gross_pay() - self.total_deductions(), 2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def normalize_phone(number: str) -> str:
    """Normalise a phone number to '+<digits>' form.

    Handles Twilio's 'whatsapp:' prefix, spaces, dashes and parentheses.
    """
    if not number:
        return ""
    number = number.strip()
    if number.lower().startswith("whatsapp:"):
        number = number[len("whatsapp:") :]
    digits = re.sub(r"[^\d]", "", number)
    return "+" + digits if digits else ""


def _match_leave_type(query: str, available) -> Optional[str]:
    """Fuzzy-map a user phrase to a stored leave type key."""
    q = query.lower()
    aliases = {
        "paid": "paid",
        "annual": "paid",
        "vacation": "paid",
        "earned": "paid",
        "privilege": "paid",
        "sick": "sick",
        "medical": "sick",
        "casual": "casual",
        "cl": "casual",
    }
    target = None
    for alias, canonical in aliases.items():
        if alias in q:
            target = canonical
            break
    available = list(available)
    if target and target in available:
        return target
    # fall back to a direct substring match against the keys themselves
    for key in available:
        if key in q:
            return key
    return None


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------


def _sample_employees() -> List[Employee]:
    return [
        Employee(
            employee_id="EMP1001",
            name="Abhishek Sharma",
            # 👉 CHANGE THIS to your own WhatsApp number to test as this employee.
            whatsapp="+919876543210",
            designation="Senior Software Engineer",
            department="Engineering",
            date_of_joining="2022-04-11",
            email="abhishek.sharma@acme.example",
            leave_balance={
                # entitled = annual entitlement; used = used so far this year;
                # this_month_used = days taken in the current calendar month.
                "paid": {"entitled": 18, "used": 6, "this_month_used": 1},
                "sick": {"entitled": 12, "used": 3, "this_month_used": 0},
                "casual": {"entitled": 12, "used": 5, "this_month_used": 2},
            },
            salary={
                "earnings": {
                    "Basic": 60000.0,
                    "HRA": 24000.0,
                    "Special Allowance": 16000.0,
                    "Conveyance": 4000.0,
                },
                "deductions": {
                    "Provident Fund": 7200.0,
                    "Professional Tax": 200.0,
                    "TDS": 8500.0,
                },
            },
            bank_account_last4="4821",
            pan="ABCPS1234K",
        ),
        Employee(
            employee_id="EMP1002",
            name="Priya Nair",
            whatsapp="+919812345678",
            designation="HR Manager",
            department="Human Resources",
            date_of_joining="2021-01-18",
            email="priya.nair@acme.example",
            leave_balance={
                "paid": {"entitled": 21, "used": 10, "this_month_used": 0},
                "sick": {"entitled": 12, "used": 1, "this_month_used": 1},
                "casual": {"entitled": 12, "used": 4, "this_month_used": 0},
            },
            salary={
                "earnings": {
                    "Basic": 75000.0,
                    "HRA": 30000.0,
                    "Special Allowance": 20000.0,
                    "Conveyance": 4000.0,
                },
                "deductions": {
                    "Provident Fund": 9000.0,
                    "Professional Tax": 200.0,
                    "TDS": 12000.0,
                },
            },
            bank_account_last4="7765",
            pan="ABNPN5678L",
        ),
    ]


# ---------------------------------------------------------------------------
# The HRMS itself
# ---------------------------------------------------------------------------


class MockHRMS:
    """In-memory HRMS. Swap for a real backend by re-implementing these methods."""

    def __init__(self, employees: Optional[List[Employee]] = None):
        employees = employees if employees is not None else _sample_employees()
        self._by_id: Dict[str, Employee] = {e.employee_id: e for e in employees}
        self._by_phone: Dict[str, Employee] = {
            normalize_phone(e.whatsapp): e for e in employees
        }

    # --- lookups ---------------------------------------------------------

    def get_employee_by_whatsapp(self, number: str) -> Optional[Employee]:
        return self._by_phone.get(normalize_phone(number))

    def get_employee(self, employee_id: str) -> Optional[Employee]:
        return self._by_id.get(employee_id)

    def list_employees(self) -> List[Employee]:
        return list(self._by_id.values())

    # --- domain queries --------------------------------------------------

    def get_leave_balance(
        self, employee_id: str, leave_type: Optional[str] = None
    ) -> Dict[str, Any]:
        emp = self.get_employee(employee_id)
        if not emp:
            return {}
        remaining = emp.leave_remaining(leave_type)
        detail = {}
        for ltype in remaining:
            bal = emp.leave_balance.get(ltype, {})
            detail[ltype] = {
                "entitled": bal.get("entitled", 0),
                "used": bal.get("used", 0),
                "remaining": bal.get("entitled", 0) - bal.get("used", 0),
                "this_month_used": bal.get("this_month_used", 0),
            }
        return detail

    def get_salary_structure(self, employee_id: str) -> Dict[str, Any]:
        emp = self.get_employee(employee_id)
        if not emp:
            return {}
        return {
            "earnings": dict(emp.salary.get("earnings", {})),
            "deductions": dict(emp.salary.get("deductions", {})),
            "gross": emp.gross_pay(),
            "total_deductions": emp.total_deductions(),
            "net": emp.net_pay(),
            "currency": CURRENCY,
        }


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

_HRMS: Optional[MockHRMS] = None


def get_hrms() -> MockHRMS:
    """Return a process-wide MockHRMS instance."""
    global _HRMS
    if _HRMS is None:
        _HRMS = MockHRMS()
    return _HRMS
