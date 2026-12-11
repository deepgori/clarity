"""
Run candidate mode twice per company on the same fetched sources, without and
with the Crustdata company record, and save both memos for the /crustdata page.

Usage (from the repo root):
    python scripts/build_crustdata_memos.py crustdata.com glean.com ramp.com
    python scripts/build_crustdata_memos.py --with-only ramp.com   # rerun one side

Writes static/crustdata/memos/<domain>.without.json and <domain>.with.json,
then rebuilds static/crustdata/memos/index.json. Enrich results are cached in
data/crustdata_cache/ for a week, so re-runs cost no Crustdata credits.
"""

import os
import sys
import json
import asyncio
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")

# Same settings as scripts/prerun_speedrun.py: generated once, viewed many times
os.environ.setdefault("CANDIDATE_MODEL", "gpt-5.5")
os.environ.setdefault("CANDIDATE_SYNTH_TIMEOUT", "180")

import time  # noqa: E402
import main  # noqa: E402
from models.schemas import CandidateResponse  # noqa: E402
from synthesis.candidate import (  # noqa: E402
    synthesize_candidate_intelligence, generate_intro_note, sources_checked_map,
)

OUT_DIR = ROOT / "static" / "crustdata" / "memos"


async def build_pair(domain: str, sides) -> dict:
    """Fetch every source once, then synthesize once per side, so the Crustdata
    record is the only input that differs between the two memos."""
    os.environ.pop("CRUSTDATA_DISABLED", None)
    fetched = await main._fetch_sources(domain)
    if fetched.error:
        raise RuntimeError(fetched.error)
    out = {}
    for label, with_cd in sides:
        if with_cd:
            os.environ.pop("CRUSTDATA_DISABLED", None)
        else:
            os.environ["CRUSTDATA_DISABLED"] = "1"   # drops company_data from sources_checked
        started = time.time()
        intel = await asyncio.wait_for(
            synthesize_candidate_intelligence(
                domain=domain, website_result=fetched.website, news_result=fetched.news,
                github_result=fetched.github, jobs_result=fetched.jobs,
                community_result=fetched.community, reviews_result=fetched.reviews,
                careers_data=fetched.careers_formatted,
                company_data_result=fetched.company_data if with_cd else None,
            ),
            timeout=float(os.environ["CANDIDATE_SYNTH_TIMEOUT"]),
        )
        note = await generate_intro_note(intel, None)
        out[label] = CandidateResponse(
            success=True, intelligence=intel, intro_note=note,
            sources_checked=sources_checked_map(fetched.news, fetched.github, fetched.jobs, fetched.community,
                                                fetched.reviews, fetched.company_data if with_cd else None),
            processing_time_ms=int((time.time() - started) * 1000),
        )
    os.environ.pop("CRUSTDATA_DISABLED", None)
    return out


async def run(domains: list[str], sides=(("without", False), ("with", True))) -> int:
    if not os.getenv("CRUSTDATA_API_KEY"):
        print("CRUSTDATA_API_KEY is not set")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for raw in domains:
        domain = main.normalize_domain(raw)
        print(f"{domain} ...", flush=True)
        try:
            pair = await build_pair(domain, sides)
        except Exception as e:
            print(f"  FAIL: {e}")
            failures += 1
            continue
        for label, resp in pair.items():
            path = OUT_DIR / f"{domain}.{label}.json"
            path.write_text(resp.model_dump_json(indent=2) + "\n")
            i = resp.intelligence
            print(f"  {label}: stage={i.stage!r}, {len(i.claims_checked)} claims, {len(i.signals)} signals, "
                  f"{len(i.evidence_gaps)} gaps, sources={sorted(k for k, v in resp.sources_checked.items() if v)}")
    os.environ.pop("CRUSTDATA_DISABLED", None)

    index = []
    for f in sorted(OUT_DIR.glob("*.with.json")):
        domain = f.name[: -len(".with.json")]
        if (OUT_DIR / f"{domain}.without.json").exists():
            name = json.loads(f.read_text())["intelligence"]["company_name"]
            index.append({"domain": domain, "company_name": name})
    order = {d: n for n, d in enumerate(main.normalize_domain(x) for x in domains)}
    index.sort(key=lambda e: order.get(e["domain"], 99))
    (OUT_DIR / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"index.json lists {len(index)} compan{'y' if len(index) == 1 else 'ies'}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    args = sys.argv[1:]
    if "--with-only" in args:
        args.remove("--with-only")
        sys.exit(asyncio.run(run(args, sides=(("with", True),))))
    sys.exit(asyncio.run(run(args)))
