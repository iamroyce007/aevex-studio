"""Actor age from verified dates only. Never inferred from appearance; portrayed (fictional) age is separate."""

from __future__ import annotations

from datetime import date

GROUPS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70+"]


def parse_date(s: str | None) -> date | None:
    if not s:
        return None
    parts = [int(p) for p in s.split("-")]
    while len(parts) < 3:
        parts.append(1)  # year-only / year-month precision: assume the earliest day (see date_precision)
    return date(parts[0], parts[1], parts[2])


def age_at(recording_date: str | None, birth_date: str | None) -> float | None:
    rd, bd = parse_date(recording_date), parse_date(birth_date)
    if rd is None or bd is None or rd < bd:
        return None
    return round((rd - bd).days / 365.2425, 2)


def group_for(age: float | None) -> str | None:
    if age is None:
        return None
    if age < 20:
        return "<20"
    if age >= 70:
        return "70+"
    lo = int(age // 10) * 10
    return f"{lo}-{lo + 9}"


def date_precision(s: str | None) -> str:
    if not s:
        return "unknown"
    return {1: "year", 2: "month", 3: "day"}[len(s.split("-"))]
