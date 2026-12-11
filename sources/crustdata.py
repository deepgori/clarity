"""
Clarity API - Crustdata source

Company record for candidate mode (fetch_company_data): headcount and its
change over time, headcount by role, funding rounds and the roles Crustdata
tracks, matched on the company's domain. It is the one source Clarity has
that doesn't come from the company itself or from a name search.

Also a thin async client for the two endpoints scripts/build_crustdata_demo.py uses:

- POST /company/enrich  (headcount, growth, funding, hiring section)
- POST /job/search      (indexed job listings, counted per company with a
                         group_by aggregation and limit 0, so no listings
                         are returned and no per-result credits are spent)

Auth is a Bearer token plus the x-api-version header (API version 2025-11-01).
The key is read from CRUSTDATA_API_KEY and never logged.
"""

import os
import json
import time
import logging
from pathlib import Path
from datetime import date, timedelta

import httpx

from models.schemas import SourceResult, SourceType

logger = logging.getLogger(__name__)

BASE_URL = "https://api.crustdata.com"
API_VERSION = "2025-11-01"
ENRICH_FIELDS = ["basic_info", "headcount", "funding", "hiring"]


class CrustdataError(RuntimeError):
    pass


def _headers() -> dict:
    key = os.getenv("CRUSTDATA_API_KEY")
    if not key:
        raise CrustdataError("CRUSTDATA_API_KEY is not set")
    return {
        "authorization": f"Bearer {key}",
        "x-api-version": API_VERSION,
        "content-type": "application/json",
    }


async def _post(client: httpx.AsyncClient, path: str, body: dict) -> tuple[object, int]:
    resp = await client.post(f"{BASE_URL}{path}", json=body, headers=_headers())
    if resp.status_code == 429:
        raise CrustdataError(f"Rate limited on {path}; retry after {resp.headers.get('retry-after', '?')}s")
    if resp.status_code == 402:
        raise CrustdataError("Out of Crustdata credits")
    if resp.status_code >= 400:
        raise CrustdataError(f"{path} returned {resp.status_code}: {resp.text[:300]}")
    credits = int(resp.headers.get("x-credits-used", "0") or 0)
    return resp.json(), credits


def _pick(d: dict | None, *path, default=None):
    cur = d
    for p in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(p)
    return default if cur is None else cur


def normalize_company(company_data: dict) -> dict:
    """Keep only the fields the demo uses, with their Crustdata field paths."""
    b = company_data.get("basic_info") or {}
    h = company_data.get("headcount") or {}
    f = company_data.get("funding") or {}
    hi = company_data.get("hiring") or {}
    return {
        "crustdata_company_id": company_data.get("crustdata_company_id"),
        "name": b.get("name"),
        "primary_domain": b.get("primary_domain"),
        "year_founded": b.get("year_founded"),
        "employee_count_range": b.get("employee_count_range"),
        "headcount_total": h.get("total"),
        "headcount_growth_qoq": _pick(h, "growth_percent", "qoq"),
        "headcount_growth_yoy": _pick(h, "growth_percent", "yoy"),
        "engineering_headcount": _pick(h, "by_role_absolute", "Engineering"),
        "openings_count": hi.get("openings_count"),
        "openings_growth_qoq": _pick(hi, "openings_growth_percent", "qoq"),
        "recent_titles": hi.get("recent_titles_csv"),
        "total_investment_usd": f.get("total_investment_usd"),
        "last_round_type": f.get("last_round_type"),
        "last_fundraise_date": f.get("last_fundraise_date"),
    }


async def enrich_companies(domains: list[str], client: httpx.AsyncClient) -> tuple[dict[str, dict], int]:
    """Enrich several domains in one request. Returns ({domain: normalized}, credits_used)."""
    data, credits = await _post(client, "/company/enrich", {"domains": domains, "fields": ENRICH_FIELDS})
    out: dict[str, dict] = {}
    for entry in data if isinstance(data, list) else []:
        matches = entry.get("matches") or []
        best = matches[0] if matches else None
        if not best or not best.get("company_data"):
            out[entry.get("matched_on")] = {"matched": False}
            continue
        norm = normalize_company(best["company_data"])
        norm["matched"] = True
        norm["confidence_score"] = best.get("confidence_score")
        norm["match_type"] = entry.get("match_type")
        out[entry.get("matched_on")] = norm
    return out, credits


async def job_counts(company_ids: list[int], client: httpx.AsyncClient, updated_since: str | None = None) -> tuple[dict[int, int], int]:
    """Count indexed job listings per company (optionally only those updated since a date)."""
    cond = {"field": "company.basic_info.crustdata_company_id", "type": "in", "value": company_ids}
    filters = cond
    if updated_since:
        filters = {"op": "and", "conditions": [cond, {"field": "metadata.date_updated", "type": "=>", "value": updated_since}]}
    body = {
        "filters": filters,
        "limit": 0,
        "aggregations": [{
            "type": "group_by", "field": "company.basic_info.crustdata_company_id",
            "agg": "count", "size": max(10, len(company_ids)),
        }],
    }
    data, credits = await _post(client, "/job/search", body)
    counts = {cid: 0 for cid in company_ids}
    for agg in (data or {}).get("aggregations") or []:
        for bucket in agg.get("buckets") or []:
            counts[int(bucket["key"])] = int(bucket["count"])
    return counts, credits


def days_ago(n: int, today: date | None = None) -> str:
    return ((today or date.today()) - timedelta(days=n)).isoformat()


# --- Company record for candidate mode ----------------------------------------------

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "crustdata_cache"
CACHE_TTL_SECONDS = 7 * 24 * 3600   # firmographics move slowly; an enrich with ENRICH_FIELDS cost 6 credits (Dec 2026)
MIN_MATCH_CONFIDENCE = 0.8

# Live traffic guard: at most this many paid enrich calls per day (cache hits are free).
# 2 credits each, so the default caps live spend at 80 credits a day.
_DAILY_USED: dict[str, int] = {}


def _daily_limit() -> int:
    try:
        return int(os.getenv("CRUSTDATA_DAILY_LIMIT", "40"))
    except ValueError:
        return 40


def _take_daily_budget() -> bool:
    today = date.today().isoformat()
    for day in [d for d in _DAILY_USED if d != today]:
        del _DAILY_USED[day]
    if _DAILY_USED.get(today, 0) >= _daily_limit():
        return False
    _DAILY_USED[today] = _DAILY_USED.get(today, 0) + 1
    return True


def configured() -> bool:
    """True when the source should run. CRUSTDATA_DISABLED=1 turns it off (used for
    with/without comparisons) without removing the key."""
    return bool(os.getenv("CRUSTDATA_API_KEY")) and not os.getenv("CRUSTDATA_DISABLED")


def company_record_url(domain: str) -> str:
    """Citation id for facts from the record. Not a web page, so it can never be
    confused with a page on the company's own site."""
    return f"crustdata://company/{domain}"


def _cache_path(domain: str) -> Path:
    return CACHE_DIR / f"{domain.replace('/', '_')}.json"


def _cache_get(domain: str) -> dict | None:
    path = _cache_path(domain)
    try:
        if time.time() - path.stat().st_mtime < CACHE_TTL_SECONDS:
            return json.loads(path.read_text())
    except (OSError, ValueError):
        pass
    return None


def _cache_set(domain: str, value: dict) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(domain).write_text(json.dumps(value))
    except OSError as e:
        logger.warning(f"Crustdata cache write failed: {e}")


_ROUND_NAMES = {
    "pre_seed": "Pre-seed", "seed": "Seed", "angel": "Angel", "secondary_market": "Secondary sale",
    "debt_financing": "Debt financing", "series_unknown": "Undisclosed round", "grant": "Grant",
    "convertible_note": "Convertible note", "corporate_round": "Corporate round",
}


def round_name(kind: str | None) -> str:
    kind = (kind or "").strip().lower()
    if kind.startswith("series_") and len(kind) <= 9:
        return "Series " + kind.split("_", 1)[1].upper()
    return _ROUND_NAMES.get(kind, kind.replace("_", " ").capitalize() or "Round")


def usd(n) -> str:
    if n is None:
        return "amount not disclosed"
    n = float(n)
    if n >= 1e9:
        return f"${n / 1e9:.2f}B".replace(".00B", "B")
    if n >= 1e6:
        return f"${n / 1e6:.1f}M".replace(".0M", "M")
    return f"${n / 1e3:.0f}K"


_NOT_NEW_MONEY = {"secondary_market", "debt_financing"}
# Rounds with no stated type say nothing about stage; they stay in the round list.
_NO_STAGE = _NOT_NEW_MONEY | {"series_unknown", ""}


def headcount_consistency(h: dict) -> dict:
    """Check the record against itself before trusting its growth figures.

    Role-level counts should not add up to more than the total, and the 12-month
    change implied by role-level growth should point the same way as the stated
    total change. When either fails, growth figures are marked unreliable.
    """
    total = h.get("total")
    roles = h.get("by_role_absolute") or {}
    growth = h.get("by_role_growth_yoy_pct") or {}
    yoy = (h.get("growth_percent") or {}).get("yoy")
    role_sum = sum(v for v in roles.values() if v)
    now = past = 0.0
    for k, v in roles.items():
        g = growth.get(k)
        if v and g is not None and g > -100:
            now += v
            past += v / (1 + g / 100)
    implied = round((now / past - 1) * 100, 1) if past else None
    problems = []
    if total and role_sum > 1.15 * total:
        problems.append(f"role-level headcounts add up to {role_sum:,}, more than the total of {total:,}")
    if implied is not None and yoy is not None and (implied > 0) != (yoy > 0) and abs(implied - yoy) > 20:
        problems.append(f"the 12-month total change is {yoy:+.0f}% but role-level changes imply {implied:+.0f}%")
    return {"headcount_consistent": not problems, "headcount_problems": problems,
            "role_headcount_sum": role_sum, "role_implied_growth_yoy": implied}


def short_titles(csv: str | None, limit: int = 110) -> str | None:
    """recent_titles_csv can run to thousands of characters; titles contain commas too."""
    if not csv:
        return None
    if len(csv) <= limit:
        return csv
    cut = csv[:limit].rsplit(", ", 1)[0]
    return cut + ", ..."


def company_facts(company_data: dict) -> dict:
    """Everything Clarity (company and candidate mode) uses from one enrich match."""
    facts = normalize_company(company_data)
    h = company_data.get("headcount") or {}
    f = company_data.get("funding") or {}
    gp = h.get("growth_percent") or {}
    roles = h.get("by_role_absolute") or {}
    series = [p for p in (h.get("timeseries") or []) if p.get("employee_count") is not None]
    consistency = headcount_consistency(h)
    primary = [m for m in (f.get("milestones") or []) if (m.get("round_type") or "") not in _NO_STAGE]
    facts.update({
        **consistency,
        "latest_primary_round": {
            "date": (primary[0].get("funding_date") or primary[0].get("date") or "")[:10],
            "type": round_name(primary[0].get("round_type")),
            "amount_usd": primary[0].get("amount_usd"),
        } if primary else None,
        "company_type": _pick(company_data, "basic_info", "company_type"),
        "headcount_as_of": series[-1]["date"][:10] if series else None,
        "headcount_growth_mom": gp.get("mom"),
        "headcount_growth_6m": gp.get("six_months"),
        "headcount_growth_2y": gp.get("two_years"),
        "largest_headcount_country": h.get("largest_headcount_country"),
        "headcount_by_role": dict(sorted(roles.items(), key=lambda kv: -(kv[1] or 0))[:8]),
        "engineering_growth_yoy": _pick(h, "by_role_growth_yoy_pct", "Engineering"),
        "num_funding_rounds": f.get("num_funding_rounds"),
        "last_round_amount_usd": f.get("last_round_amount_usd"),
        "rounds": [
            {
                "date": (m.get("funding_date") or m.get("date") or "")[:10],
                "type": round_name(m.get("round_type")),
                "amount_usd": m.get("amount_usd"),
                "lead_investors": m.get("lead_investors"),
                "investors": ", ".join((m.get("investors") or "").split(", ")[:8]) or None,
            }
            for m in (f.get("milestones") or [])[:6]
        ],
    })
    return facts


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:+.0f}%"


def format_company_record(domain: str, facts: dict) -> str:
    """Prompt text for the record. Every line is a fact with its period."""
    cite = company_record_url(domain)
    lines = [
        f"Citation URL for every fact below: {cite}",
        f"Matched on domain {domain} (match confidence {facts.get('confidence_score')}).",
        f"Name: {facts.get('name')}. Founded: {facts.get('year_founded') or 'not listed'}. "
        f"Type: {facts.get('company_type') or 'not listed'}. Size range: {facts.get('employee_count_range') or 'not listed'}.",
    ]
    if facts.get("headcount_total") is not None:
        lines.append(
            f"Headcount (Crustdata estimate, as of {facts.get('headcount_as_of') or 'latest'}): about {facts['headcount_total']}. "
            f"Largest country: {facts.get('largest_headcount_country') or 'not listed'}."
        )
        lines.append(
            # No 1-month change: it swings wildly on profile churn (Linear -31%, Ramp +95%)
            "Headcount change: "
            f"{_pct(facts.get('headcount_growth_qoq'))} over 3 months, "
            f"{_pct(facts.get('headcount_growth_6m'))} over 6 months, {_pct(facts.get('headcount_growth_yoy'))} over 12 months, "
            f"{_pct(facts.get('headcount_growth_2y'))} over 2 years."
        )
    if facts.get("headcount_problems"):
        lines.append(
            "WARNING, the record disagrees with itself: " + "; ".join(facts["headcount_problems"])
            + ". Treat every headcount change and role count above and below as unreliable: do not use them for "
            "signals, claims or questions. You may say the record's headcount figures are inconsistent."
        )
    if facts.get("headcount_by_role"):
        lines.append("Headcount by role: " + ", ".join(f"{k} {v}" for k, v in facts["headcount_by_role"].items()) + ".")
    if facts.get("engineering_growth_yoy") is not None:
        lines.append(f"Engineering headcount change over 12 months: {_pct(facts['engineering_growth_yoy'])}.")
    if facts.get("total_investment_usd") is not None or facts.get("rounds"):
        lines.append(
            f"Funding recorded: {usd(facts.get('total_investment_usd'))} in total across "
            f"{facts.get('num_funding_rounds') or len(facts.get('rounds') or [])} rounds (all round types, including debt and secondary sales if listed)."
        )
        lp = facts.get("latest_primary_round")
        if lp:
            lines.append(f"Latest round of new equity with a stated type (not debt, a secondary sale or an undisclosed round): {lp['type']}, {usd(lp.get('amount_usd'))}, {lp['date']}.")
        for r in facts.get("rounds") or []:
            parts = []
            if r.get("lead_investors"):
                parts.append(f"led by {r['lead_investors']}")
            if r.get("investors"):
                parts.append(f"investors include {r['investors']}")
            who = "; ".join(parts) or "investors not listed"
            lines.append(f"  - {r['date']}: {r['type']}, {usd(r.get('amount_usd'))}, {who}.")
    if facts.get("openings_count") is not None:
        titles = short_titles(facts.get("recent_titles"), 300)
        lines.append(
            f"Open roles Crustdata tracks: {facts['openings_count']}"
            + (f" (recent titles: {titles})" if titles else "")
            + ". This count can trail the company's own job board."
        )
    return "\n".join(lines)


async def fetch_company_data(domain: str) -> SourceResult:
    """Candidate-mode source. Never raises: a miss is reported as not fetched."""
    def miss(reason: str) -> SourceResult:
        return SourceResult(source_type=SourceType.COMPANY_DATA, url="", content="", fetched=False, error=reason)

    if not configured():
        return miss("Crustdata not configured")
    cached = _cache_get(domain)
    if cached is None:
        if not _take_daily_budget():
            logger.warning(f"Crustdata daily limit reached, skipping {domain}")
            return miss("Crustdata daily limit reached")
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                data, credits = await _post(client, "/company/enrich", {"domains": [domain], "fields": ENRICH_FIELDS})
        except (CrustdataError, httpx.HTTPError) as e:
            logger.warning(f"Crustdata enrich failed for {domain}: {e}")
            return miss("Crustdata request failed")
        entry = data[0] if isinstance(data, list) and data else {}
        best = (entry.get("matches") or [None])[0]
        if best and best.get("company_data") and (best.get("confidence_score") or 0) >= MIN_MATCH_CONFIDENCE:
            cached = {"matched": True, "confidence_score": best.get("confidence_score"), "company_data": best["company_data"]}
        else:
            cached = {"matched": False}
        _cache_set(domain, cached)
        logger.info(f"Crustdata enrich {domain}: matched={cached['matched']} credits={credits}")
    if not cached.get("matched"):
        return miss("No Crustdata record matched this domain")
    facts = company_facts(cached["company_data"])
    facts["confidence_score"] = cached.get("confidence_score")
    return SourceResult(
        source_type=SourceType.COMPANY_DATA,
        url=company_record_url(domain),
        content=format_company_record(domain, facts),
        fetched=True,
        data=facts,
    )


import re as _re

_TOTAL_RE = _re.compile(r"Total open positions: (\d+)")


def board_listing_count(jobs_result) -> int | None:
    """Listings on the job board Clarity found, or None when it found none."""
    if not jobs_result or isinstance(jobs_result, Exception) or not jobs_result.fetched:
        return None
    m = _TOTAL_RE.search(jobs_result.content or "")
    return int(m.group(1)) if m else None


def board_wrong_company(listings: int | None, facts: dict | None) -> bool:
    """Job boards are found by guessing a slug from the name, the record by domain. A board
    with a listing or two, for a company the record says has many open roles, is almost
    always another company's board (or a dead one)."""
    tracked = (facts or {}).get("openings_count") or 0
    return listings is not None and listings <= 2 and tracked >= 10


def hiring_status_line(facts: dict | None, board_has_listings: bool) -> str | None:
    """Hiring status decided in code, never by the model.

    An empty job board alone never means "not hiring". When no board Clarity found
    lists roles, the record decides what the memo may say: roles Crustdata tracks
    first, then headcount change, and only if the record agrees with itself.
    """
    if not facts or board_has_listings:
        return None
    tracked = facts.get("openings_count") or 0
    titles = short_titles(facts.get("recent_titles"))
    reliable = facts.get("headcount_consistent", True)
    yoy, qoq = facts.get("headcount_growth_yoy"), facts.get("headcount_growth_qoq")
    y, q = yoy or 0.0, qoq or 0.0
    lead = "no roles on the Greenhouse, Lever or Ashby boards Clarity found"

    growth = ""
    if reliable and y >= 15:
        growth = f"headcount grew {y:.0f}% over 12 months"
    elif reliable and q >= 5:
        growth = f"headcount grew {q:.0f}% over 3 months"

    if tracked >= 3:
        line = f"Hiring, not on a job board: {lead}, but Crustdata tracks {tracked} open roles"
        line += f" ({titles})" if titles else ""
        return line + (f", and {growth}." if growth else ".")
    tracked_txt = (f" Crustdata tracks {tracked} open role{'s' if tracked != 1 else ''}"
                   + (f": {titles}." if titles else ".")) if tracked else ""
    if not reliable:
        return (f"Unclear: {lead}, and the Crustdata record's headcount figures disagree with each other, "
                f"so headcount change can't settle it.{tracked_txt}")
    if yoy is None and qoq is None:
        return f"Unknown: {lead}, and no headcount history to compare.{tracked_txt}"
    if growth:
        return f"Hiring, not on a job board: {lead}, but {growth} (Crustdata).{tracked_txt}"
    if y <= -10:
        return f"Probably not hiring much: {lead}, and headcount fell {abs(y):.0f}% over 12 months (Crustdata).{tracked_txt}"
    return f"Unclear: {lead}, and headcount changed {y:+.0f}% over 12 months (Crustdata).{tracked_txt}"
