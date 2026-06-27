"""
Salary-slip PDF generation (fpdf2).

`generate_salary_slip(employee, month, year, out_dir)` renders a one-page salary
slip and returns the path to the written PDF. Pure function of its inputs (plus an
output directory), so it's easy to call from the WhatsApp orchestrator or a CLI.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Optional

from fpdf import FPDF

from .mock_hrms import Employee, CURRENCY_SYMBOL

COMPANY_NAME = "ACME Technologies Pvt. Ltd."
COMPANY_ADDRESS = "4th Floor, Cyber Tower, Bengaluru, KA 560103"

_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def _money(amount: float) -> str:
    """Format a number as 'Rs. 1,23,456.00' (Indian grouping)."""
    s = f"{amount:,.2f}"  # 123,456.00 (Western grouping)
    # Convert to Indian grouping for the integer part.
    intpart, dot, frac = s.partition(".")
    neg = intpart.startswith("-")
    intpart = intpart.lstrip("-").replace(",", "")
    if len(intpart) > 3:
        last3 = intpart[-3:]
        rest = intpart[:-3]
        rest = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", rest)
        intpart = rest + "," + last3
    return f"{CURRENCY_SYMBOL} {'-' if neg else ''}{intpart}.{frac}"


def safe_filename(*parts: str) -> str:
    raw = "_".join(str(p) for p in parts)
    return re.sub(r"[^A-Za-z0-9_.-]", "_", raw)


class _SlipPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 15)
        self.cell(0, 8, COMPANY_NAME, ln=True, align="C")
        self.set_font("Helvetica", "", 9)
        self.cell(0, 5, COMPANY_ADDRESS, ln=True, align="C")
        self.ln(2)
        self.set_draw_color(180, 180, 180)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)

    def footer(self):
        self.set_y(-18)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.multi_cell(
            0, 4,
            "This is a system-generated salary slip and does not require a signature.",
            align="C",
        )


def generate_salary_slip(
    employee: Employee,
    month: Optional[int] = None,
    year: Optional[int] = None,
    out_dir: str = "generated_slips",
) -> str:
    """Render a salary slip PDF for `employee` for the given month/year.

    Defaults to the current month/year. Returns the absolute file path.
    """
    now = datetime.now()
    month = month or now.month
    year = year or now.year
    month_name = _MONTHS[month - 1]

    os.makedirs(out_dir, exist_ok=True)

    pdf = _SlipPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # --- title band ------------------------------------------------------
    pdf.set_fill_color(33, 84, 145)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, f"Salary Slip - {month_name} {year}", ln=True, align="C", fill=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    # --- employee details ------------------------------------------------
    pdf.set_font("Helvetica", "", 10)
    left = [
        ("Employee ID", employee.employee_id),
        ("Name", employee.name),
        ("Designation", employee.designation),
        ("Department", employee.department),
    ]
    right = [
        ("Date of Joining", employee.date_of_joining),
        ("PAN", employee.pan),
        ("Bank A/C", "XXXX" + employee.bank_account_last4),
        ("Pay Period", f"{month_name} {year}"),
    ]
    for (l_label, l_val), (r_label, r_val) in zip(left, right):
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(35, 6, f"{l_label}:", border=0)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(60, 6, str(l_val), border=0)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(35, 6, f"{r_label}:", border=0)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, str(r_val), border=0, ln=True)
    pdf.ln(3)

    earnings = employee.salary.get("earnings", {})
    deductions = employee.salary.get("deductions", {})

    # --- earnings / deductions table ------------------------------------
    col_w = 47.5
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(230, 236, 245)
    pdf.cell(col_w, 7, "Earnings", border=1, align="L", fill=True)
    pdf.cell(col_w, 7, "Amount", border=1, align="R", fill=True)
    pdf.cell(col_w, 7, "Deductions", border=1, align="L", fill=True)
    pdf.cell(col_w, 7, "Amount", border=1, align="R", fill=True, ln=True)

    pdf.set_font("Helvetica", "", 10)
    e_items = list(earnings.items())
    d_items = list(deductions.items())
    rows = max(len(e_items), len(d_items))
    for i in range(rows):
        if i < len(e_items):
            e_name, e_amt = e_items[i]
            pdf.cell(col_w, 7, f" {e_name}", border=1)
            pdf.cell(col_w, 7, _money(e_amt) + " ", border=1, align="R")
        else:
            pdf.cell(col_w, 7, "", border=1)
            pdf.cell(col_w, 7, "", border=1)
        if i < len(d_items):
            d_name, d_amt = d_items[i]
            pdf.cell(col_w, 7, f" {d_name}", border=1)
            pdf.cell(col_w, 7, _money(d_amt) + " ", border=1, align="R", ln=True)
        else:
            pdf.cell(col_w, 7, "", border=1)
            pdf.cell(col_w, 7, "", border=1, ln=True)

    gross = round(sum(earnings.values()), 2)
    total_ded = round(sum(deductions.values()), 2)
    net = round(gross - total_ded, 2)

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(230, 236, 245)
    pdf.cell(col_w, 7, " Gross Earnings", border=1, fill=True)
    pdf.cell(col_w, 7, _money(gross) + " ", border=1, align="R", fill=True)
    pdf.cell(col_w, 7, " Total Deductions", border=1, fill=True)
    pdf.cell(col_w, 7, _money(total_ded) + " ", border=1, align="R", fill=True, ln=True)
    pdf.ln(4)

    # --- net pay ---------------------------------------------------------
    pdf.set_fill_color(33, 84, 145)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 9, f"  Net Pay: {_money(net)}", ln=True, fill=True)
    pdf.set_text_color(0, 0, 0)

    # --- write file ------------------------------------------------------
    fname = safe_filename(employee.employee_id, month_name, year) + ".pdf"
    path = os.path.abspath(os.path.join(out_dir, fname))
    pdf.output(path)
    return path
