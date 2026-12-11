"""
Run Clarity's company mode (the account brief behind /api/company) twice per
target on the same fetched sources, without and with the Crustdata company
record, and save both briefs for the /crustdata page.

Usage (from the repo root):
    python scripts/build_crustdata_memos.py glean.com ramp.com decagon.ai
    python scripts/build_crustdata_memos.py --seller crustdata.com ramp.com
    python scripts/build_crustdata_memos.py --with-only ramp.com   # rerun one side

Writes static/crustdata/memos/<domain>.without.json and <domain>.with.json
(ClarityResponse JSON), then rebuilds static/crustdata/memos/index.json.
Enrich results are cached in data/crustdata_cache/ for a week, so re-runs cost
no Crustdata credits.
"""

import os
import sys
import json
import time
import asyncio
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")

import main  # noqa: E402
from agent import generate_clarity_email  # noqa: E402
from models.schemas import ClarityResponse  # noqa: E402
from synthesis.engine import synthesize_intelligence  # noqa: E402
from synthesis.candidate import sources_checked_map  # noqa: E402

OUT_DIR = ROOT / "static" / "crustdata" / "memos"
DEFAULT_SELLER = "crustdata.com"


async def build_pair(domain: str, seller: str, sides) -> dict:
    """Fetch every source once, then synthesize once per side, so the Crustdata
    record is the only input that differs between the two briefs."""
    os.environ.pop("CRUSTDATA_DISABLED", None)
    fetched = await main._fetch_sources(domain, seller)
    if fetched.error:
        raise RuntimeError(fetched.error)
    selling = (fetched.seller_content or "our product")[:300].strip()
    out = {}
    for label, with_cd in sides:
        if with_cd:
            os.environ.pop("CRUSTDATA_DISABLED", None)
        else:
            os.environ["CRUSTDATA_DISABLED"] = "1"   # drops company_data from sources_checked
        started = time.time()
        intel = await asyncio.wait_for(
            synthesize_intelligence(
                domain=domain, website_result=fetched.website,
                news_result=fetched.news or fetched.website,
                github_result=fetched.github or fetched.website,
                jobs_result=fetched.jobs, community_result=fetched.community,
                reviews_result=fetched.reviews, seller_content=fetched.seller_content,
                careers_data=fetched.careers_formatted,
                company_data_result=fetched.company_data if with_cd else None,
            ),
            timeout=90.0,
        )
        email = await generate_clarity_email(intelligence=intel, selling=selling)
        out[label] = ClarityResponse(
            success=True, intelligence=intel, suggested_email=email,
            sources_checked=sources_checked_map(fetched.news, fetched.github, fetched.jobs, fetched.community,
                                                fetched.reviews, fetched.company_data if with_cd else None),
            processing_time_ms=int((time.time() - started) * 1000),
        )
    os.environ.pop("CRUSTDATA_DISABLED", None)
    return out


async def run(domains: list[str], seller: str, sides=(("without", False), ("with", True))) -> int:
    if not os.getenv("CRUSTDATA_API_KEY"):
        print("CRUSTDATA_API_KEY is not set")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for raw in domains:
        domain = main.normalize_domain(raw)
        print(f"{domain} (seller {seller}) ...", flush=True)
        try:
            pair = await build_pair(domain, seller, sides)
        except Exception as e:
            print(f"  FAIL: {e}")
            failures += 1
            continue
        for label, resp in pair.items():
            data = json.loads(resp.model_dump_json())
            data["seller_domain"] = seller
            (OUT_DIR / f"{domain}.{label}.json").write_text(json.dumps(data, indent=2) + "\n")
            i = resp.intelligence
            print(f"  {label}: stage={i.stage!r}, {len(i.signals)} signals, {len(i.contradictions)} contradictions, "
                  f"relevance={i.sales_strategy.relevance_score}, ignored={i.ignored_sources}, "
                  f"sources={sorted(k for k, v in resp.sources_checked.items() if v)}")
    os.environ.pop("CRUSTDATA_DISABLED", None)

    index = []
    for f in sorted(OUT_DIR.glob("*.with.json")):
        domain = f.name[: -len(".with.json")]
        if (OUT_DIR / f"{domain}.without.json").exists():
            d = json.loads(f.read_text())
            index.append({"domain": domain, "company_name": d["intelligence"]["company_name"],
                          "seller_domain": d.get("seller_domain", "")})
    order = {d: n for n, d in enumerate(main.normalize_domain(x) for x in domains)}
    index.sort(key=lambda e: order.get(e["domain"], 99))
    (OUT_DIR / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"index.json lists {len(index)} compan{'y' if len(index) == 1 else 'ies'}")
    return 1 if failures else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(2)
    sides = (("without", False), ("with", True))
    if "--with-only" in args:
        args.remove("--with-only")
        sides = (("with", True),)
    seller = DEFAULT_SELLER
    if "--seller" in args:
        i = args.index("--seller")
        seller = main.normalize_domain(args[i + 1])
        del args[i:i + 2]
    sys.exit(asyncio.run(run(args, seller, sides)))
