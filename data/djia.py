"""Historical DJIA membership for backtests.

One baseline list, then the later S&P Dow Jones Indices changes. A date is
covered from 2020-08-31 through 2026-12-03. No constituent change after
2026-06-29 was found on that review date. Earlier reconstitutions are not
encoded: several of them are ticker successions whose Yahoo series are gone,
including DWDP and UTX.

Changes are effective before the open, so the new member is eligible on the
effective date.

Sources:
- https://press.spglobal.com/2020-08-24-Salesforce-com-Amgen-and-Honeywell-International-Set-to-Join-Dow-Jones-Industrial-Average
- https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20240220-1470711/1470711_djiadjtawbajblu-feb2024.pdf
- https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20241101-1475162/1475162_djiadjuaintcdowaes.pdf
- https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20260623-1484126/1484126_djiavzjune2026.pdf
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

COVERED_START = date(2020, 8, 31)
COVERED_END = date(2026, 12, 3)

# Membership effective before the open on 2020-08-31.
_BASELINE: tuple[str, ...] = (
    "AAPL",
    "AMGN",
    "AXP",
    "BA",
    "CAT",
    "CRM",
    "CSCO",
    "CVX",
    "DIS",
    "DOW",
    "GS",
    "HD",
    "HON",
    "IBM",
    "INTC",
    "JNJ",
    "JPM",
    "KO",
    "MCD",
    "MMM",
    "MRK",
    "MSFT",
    "NKE",
    "PG",
    "TRV",
    "UNH",
    "V",
    "VZ",
    "WBA",
    "WMT",
)

# (effective date, additions, removals)
_CHANGES: tuple[tuple[date, tuple[str, ...], tuple[str, ...]], ...] = (
    (date(2024, 2, 26), ("AMZN",), ("WBA",)),
    (date(2024, 11, 8), ("NVDA", "SHW"), ("DOW", "INTC")),
    (date(2026, 6, 29), ("GOOGL",), ("VZ",)),
)

_NAMES: dict[str, str] = {
    "AAPL": "Apple Inc.",
    "AMGN": "Amgen Inc.",
    "AMZN": "Amazon.com Inc.",
    "AXP": "American Express Company",
    "BA": "Boeing Company",
    "CAT": "Caterpillar Inc.",
    "CRM": "Salesforce, Inc.",
    "CSCO": "Cisco Systems, Inc.",
    "CVX": "Chevron Corporation",
    "DIS": "The Walt Disney Company",
    "DOW": "Dow Inc.",
    "GOOGL": "Alphabet Inc.",
    "GS": "The Goldman Sachs Group, Inc.",
    "HD": "The Home Depot, Inc.",
    "HON": "Honeywell International Inc.",
    "IBM": "International Business Machines Corporation",
    "INTC": "Intel Corporation",
    "JNJ": "Johnson & Johnson",
    "JPM": "JPMorgan Chase & Co.",
    "KO": "The Coca-Cola Company",
    "MCD": "McDonald's Corporation",
    "MMM": "3M Company",
    "MRK": "Merck & Co., Inc.",
    "MSFT": "Microsoft Corporation",
    "NKE": "NIKE, Inc.",
    "NVDA": "NVIDIA Corporation",
    "PG": "The Procter & Gamble Company",
    "SHW": "The Sherwin-Williams Company",
    "TRV": "The Travelers Companies, Inc.",
    "UNH": "UnitedHealth Group Incorporated",
    "V": "Visa Inc.",
    "VZ": "Verizon Communications Inc.",
    "WBA": "Walgreens Boots Alliance Inc.",
    "WMT": "Walmart Inc.",
}

_HON_RENAME = date(2026, 6, 29)
_COVERAGE = (
    "DJIA membership is verified only from "
    f"{COVERED_START.isoformat()} through {COVERED_END.isoformat()}."
)

HISTORICAL_TICKERS = frozenset(_BASELINE).union(*(added for _, added, _ in _CHANGES))


def get_djia_constituents(as_of: date) -> tuple[str, ...]:
    """Return the 30 DJIA tickers eligible on ``as_of``, in ticker order."""
    when = _require_covered(as_of)
    members = set(_BASELINE)
    for effective, added, removed in _CHANGES:
        if when >= effective:
            members.difference_update(removed)
            members.update(added)
    if len(members) != 30:
        raise RuntimeError("DJIA membership did not contain 30 stocks.")
    return tuple(sorted(members))


def constituents_available(as_of: date, available) -> tuple[str, ...]:
    """Return the DJIA members on ``as_of`` that have a downloaded price history."""
    have = set(available)
    return tuple(symbol for symbol in get_djia_constituents(as_of) if symbol in have)


def constituents_for_range(start: date, end: date) -> tuple[str, ...]:
    """Return every ticker eligible on at least one day of the inclusive range."""
    if end < start:
        raise ValueError("The end date must be on or after the start date.")
    _require_covered(start)
    _require_covered(end)
    days = {start, end}
    for effective, _added, _removed in _CHANGES:
        if start < effective <= end:
            days.add(effective)
            previous = effective - timedelta(days=1)
            if previous >= start:
                days.add(previous)
    members: set[str] = set()
    for day in days:
        members.update(get_djia_constituents(day))
    return tuple(sorted(members))


def company_name(symbol: str, as_of: date | None = None) -> str:
    """Return the company name used in an identified prompt on ``as_of``."""
    when = None if as_of is None else _as_date(as_of)
    if symbol == "HON" and when is not None and when >= _HON_RENAME:
        return "Honeywell Technologies Inc."
    try:
        return _NAMES[symbol]
    except KeyError as exc:
        raise ValueError(f"Unknown DJIA ticker: {symbol}.") from exc


def _require_covered(value: date) -> date:
    when = _as_date(value)
    if when < COVERED_START or when > COVERED_END:
        raise ValueError(_COVERAGE)
    return when


def _as_date(value: date) -> date:
    if isinstance(value, datetime):
        return value.date()
    if type(value) is date:
        return value
    raise ValueError("DJIA membership needs a date.")
