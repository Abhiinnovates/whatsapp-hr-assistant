"""
HRMS package: mock employee data store and salary-slip PDF generation.

The mock HRMS (`mock_hrms.MockHRMS`) is deliberately behind a small, explicit
interface (get_employee_by_whatsapp / get_leave_balance / get_salary_structure /
...). To move to a real backend (e.g. Zoho People) later, implement the same
methods against the real API and swap the instance in — nothing else changes.
"""

from .mock_hrms import MockHRMS, Employee, get_hrms

__all__ = ["MockHRMS", "Employee", "get_hrms"]
