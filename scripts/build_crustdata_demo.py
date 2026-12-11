"""
Build the data behind /crustdata: "Is this company hiring?"

For each company it collects three views of hiring and writes one JSON file
the static page renders (static/crustdata/demo.json):

1. The company's live job board (Ashby / Greenhouse public APIs, verified slug).
2. What Clarity's own job-board detection found (slug guessing across
   Greenhouse, Lever and Ashby), to show where it fails.
3. Crustdata: /company/enrich (headcount growth, openings_count, funding)
   and /job/search counts (all indexed listings, and those updated in the
   last 30 days).

The hiring verdict is decided in code (hiring_verdict below), not by the LLM.
The LLM only writes a two-sentence brief from the same facts.

Crustdata responses are cached in data/crustdata_cache.json (git-ignored) so
re-running the build does not spend credits again. Use --refresh to refetch.

Usage:
    venv/bin/python scripts/build_crustdata_demo.py [--refresh] [--no-llm]
"""

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from sources import crustdata  # noqa: E402
from sources import jobs as clarity_jobs  # noqa: E402

CACHE = ROOT / "data" / "crustdata_cache.json"
OUT = ROOT / "static" / "crustdata" / "demo.json"

# (domain, ATS platform, board slug) - slugs verified by hand against the public APIs.
COMPANIES = [
    ("crustdata.com", "ashby", "crustdata"),
    ("ramp.com", "ashby", "ramp"),
    ("glean.com", "greenhouse", "gleanwork"),
    ("decagon.ai", "ashby", "decagon"),
    ("merge.dev", "ashby", "merge"),
]


# ---------------------------------------------------------------- live boards

async def live_board_count(platform: str, slug: str, client: httpx.AsyncClient) -> int | None:
    if platform == "ashby":
        url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
    elif platform == "greenhouse":
        url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"
    else:
        return None
    r = await client.get(url)
    if r.status_code != 200:
        return None
    return len((r.json() or {}).get("jobs") or [])


async def clarity_detection(domain: str, client: httpx.AsyncClient) -> dict:
    """Replicates the order sources/jobs.py tries boards in and reports the first hit."""
    fetchers = (
        ("Greenhouse", clarity_jobs._fetch_greenhouse_jobs),
        ("Lever", clarity_jobs._fetch_lever_jobs),
        ("Ashby", clarity_jobs._fetch_ashby_jobs),
    )
    for slug in clarity_jobs._extract_company_slug_variants(domain)[:4]:
        for platform, fn in fetchers:
            try:
                found = await fn(slug, client)
            except Exception:
                found = None
            if found:
                return {"platform": platform, "slug": slug, "count": len(found),
                        "sample_titles": [j.get("title") for j in found[:2]]}
    return {"platform": None, "slug": None, "count": 0, "sample_titles": []}


# ---------------------------------------------------------------- the rule

def hiring_verdict(live_openings: int | None, growth_yoy: float | None, growth_qoq: float | None) -> dict:
    """Decide hiring status in code. An empty job board alone never means 'not hiring'."""
    yoy = growth_yoy or 0.0
    qoq = growth_qoq or 0.0
    if live_openings:
        return {"status": "hiring", "label": "Hiring",
                "reason": f"{live_openings} open roles on its job board"}
    if yoy >= 15 or qoq >= 5:
        return {"status": "hiring_elsewhere", "label": "Hiring, not on a public board",
                "reason": f"no public listings, but headcount grew {yoy:.0f}% in a year"}
    if yoy <= -10:
        return {"status": "not_hiring", "label": "Probably not hiring",
                "reason": f"no public listings and headcount fell {abs(yoy):.0f}% in a year"}
    return {"status": "unclear", "label": "Unclear",
            "reason": "no public listings and flat headcount"}


def clarity_alone(detected: dict, domain: str, slug_ok: bool) -> dict:
    if detected["count"] == 0:
        return {"label": "No listings found",
                "note": "Before the fix, GPT-4o read this as \"not hiring\"."}
    if not slug_ok:
        return {"label": f"{detected['count']} listing on the wrong board",
                "note": f"Matched {detected['platform']} board \"{detected['slug']}\", "
                        f"which lists: {', '.join(t for t in detected['sample_titles'] if t)}."}
    return {"label": f"{detected['count']}{'+' if detected['count'] >= 25 else ''} listings",
            "note": f"Found on {detected['platform']}."}


# ---------------------------------------------------------------- LLM brief

BRIEF_PROMPT = """Write a two-sentence hiring brief about {name} for someone deciding whether to reach out.
Use ONLY these facts. After each fact you use, cite its source in square brackets exactly as written in the list.
Do not change or soften the verdict. Do not link facts with cause-and-effect words (reflecting, because, due to, driven by).
State amounts exactly as labeled; total raised is across all rounds, not one round. No em dashes. No hype words. Plain, specific English.

Verdict (decided by code): {verdict}

Facts:
{facts}"""


def _facts(c: dict) -> str:
    cd = c["crustdata"]
    lines = [
        f"- Live job board open roles: {c['live_board']['count']} [{c['live_board']['platform']} board]",
        f"- Headcount: {cd.get('headcount_total')} [headcount.total]",
        f"- Headcount growth, last 12 months: {round(cd.get('headcount_growth_yoy') or 0, 1)}% [headcount.growth_percent.yoy]",
        f"- Headcount growth, last quarter: {round(cd.get('headcount_growth_qoq') or 0, 1)}% [headcount.growth_percent.qoq]",
        f"- Engineering headcount: {cd.get('engineering_headcount')} [headcount.by_role_absolute.Engineering]",
        f"- Most recent funding event type and date (amount not given): {cd.get('last_round_type')} on {cd.get('last_fundraise_date')} [funding.last_round_type]",
        f"- Total raised to date across all rounds (USD): {cd.get('total_investment_usd')} [funding.total_investment_usd]",
    ]
    if cd.get("recent_titles"):
        lines.append(f"- Recent job titles: {cd['recent_titles'][:200]} [hiring.recent_titles_csv]")
    return "\n".join(lines)


async def write_brief(c: dict) -> str | None:
    from openai import AsyncOpenAI
    client = AsyncOpenAI()
    model = os.getenv("DEMO_BRIEF_MODEL", "gpt-4o-mini")
    prompt = BRIEF_PROMPT.format(name=c["name"], verdict=f"{c['verdict']['label']}: {c['verdict']['reason']}",
                                 facts=_facts(c))
    resp = await client.chat.completions.create(
        model=model, temperature=0.2, max_tokens=220,
        messages=[{"role": "user", "content": prompt}],
    )
    text = (resp.choices[0].message.content or "").strip()
    return re.sub(r"\s*[—–]\s*", ", ", text)  # house style: no em/en dashes


# ---------------------------------------------------------------- build

async def main(refresh: bool, use_llm: bool) -> None:
    domains = [d for d, _, _ in COMPANIES]
    cache = json.loads(CACHE.read_text()) if CACHE.exists() and not refresh else {}
    credits = 0

    async with httpx.AsyncClient(timeout=20, follow_redirects=True,
                                 headers={"User-Agent": "ClarityBot/1.0 (company-research)"}) as client:
        if "enrich" not in cache:
            cache["enrich"], used = await crustdata.enrich_companies(domains, client)
            credits += used
        ids = [cache["enrich"][d]["crustdata_company_id"] for d in domains if cache["enrich"].get(d, {}).get("matched")]
        if "jobs_all" not in cache:
            counts, used = await crustdata.job_counts(ids, client)
            cache["jobs_all"] = {str(k): v for k, v in counts.items()}
            credits += used
        if "jobs_30d" not in cache:
            since = crustdata.days_ago(30)
            counts, used = await crustdata.job_counts(ids, client, updated_since=since)
            cache["jobs_30d"] = {str(k): v for k, v in counts.items()}
            cache["jobs_30d_since"] = since
            credits += used
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=1))

        live = await asyncio.gather(*[live_board_count(p, s, client) for _, p, s in COMPANIES])
        detected = await asyncio.gather(*[clarity_detection(d, client) for d in domains])

    companies = []
    for (domain, platform, slug), live_count, det in zip(COMPANIES, live, detected):
        cd = cache["enrich"].get(domain) or {}
        cid = str(cd.get("crustdata_company_id"))
        slug_ok = det["slug"] == slug and (det["platform"] or "").lower() == platform
        c = {
            "domain": domain,
            "name": cd.get("name") or domain,
            "live_board": {"platform": platform.capitalize(), "slug": slug, "count": live_count},
            "clarity_detected": det,
            "clarity_alone": clarity_alone(det, domain, slug_ok),
            "crustdata": cd,
            "crustdata_job_search": {"all_indexed": cache["jobs_all"].get(cid),
                                     "updated_last_30d": cache["jobs_30d"].get(cid)},
            "verdict": hiring_verdict(live_count, cd.get("headcount_growth_yoy"), cd.get("headcount_growth_qoq")),
        }
        companies.append(c)

    if use_llm:
        briefs = await asyncio.gather(*[write_brief(c) for c in companies], return_exceptions=True)
        for c, b in zip(companies, briefs):
            c["brief"] = None if isinstance(b, Exception) else b

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "as_of": date.today().isoformat(),
        "jobs_30d_since": cache.get("jobs_30d_since"),
        "companies": companies,
    }, indent=1))
    print(f"Wrote {OUT.relative_to(ROOT)} ({len(companies)} companies). Crustdata credits used this run: {credits}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="refetch Crustdata data (spends credits)")
    ap.add_argument("--no-llm", action="store_true", help="skip the LLM briefs")
    args = ap.parse_args()
    asyncio.run(main(args.refresh, not args.no_llm))
