"""Company (sales) mode with the Crustdata company record. No network or OpenAI calls."""

import asyncio
import json

import pytest

import main
from models.schemas import SourceResult, SourceType, CompanyIntelligence
from synthesis import engine
from synthesis.engine import apply_company_record_gates

RECORD = "crustdata://company/acme.dev"


@pytest.fixture(autouse=True)
def _no_crustdata(monkeypatch):
    monkeypatch.setenv("CRUSTDATA_DISABLED", "1")


def src(kind, url, content="data", fetched=True, data=None):
    return SourceResult(source_type=kind, url=url, content=content, fetched=fetched, data=data)


def facts(**kw):
    base = {"openings_count": 24, "recent_titles": "Account Executive,Backend Engineer",
            "headcount_consistent": True, "headcount_growth_yoy": 31.0, "headcount_growth_qoq": 6.0}
    base.update(kw)
    return base


def parsed(**kw):
    p = {
        "company_name": "Acme", "domain": "acme.dev", "what_they_do": "Deploy tooling.",
        "industry": "Developer tools", "stage": "Series B, $40M in Mar 2025",
        "signals": [], "contradictions": [],
        "sales_strategy": {
            "relevance_score": 0.6, "relevance_reasoning": "Fits.", "recommended_angle": "Speed.",
            "conversation_starter": "How are you onboarding 30% more people?",
            "avoid_topics": [], "timing_assessment": "Good timing.", "decision_maker_profile": "VP Eng",
        },
        "tech_stack": [], "hiring_signals": [], "sources_used": ["https://acme.dev"],
        "overall_confidence": 0.7, "data_freshness": "Data is current as of 2026-12-10",
    }
    p.update(kw)
    return p


def gates(p, **kw):
    args = dict(facts=facts(), record_url=RECORD, board_has_listings=False, careers_available=False)
    args.update(kw)
    return apply_company_record_gates(p, **args)


def test_record_citations_point_at_the_record():
    p = parsed(
        signals=[{"signal": "Headcount up 31% over 12 months", "implication": "Scaling.",
                  "source_url": "Crustdata company record", "confidence": 0.8}],
        contradictions=[{"claim_a": "A 500-person team", "source_a": "https://acme.dev",
                         "claim_b": "About 120 people", "source_b": "Company record (Crustdata)",
                         "resolution": "Counts contractors.", "sales_implication": "Smaller buyer."}],
    )
    out = gates(p, board_has_listings=True)
    assert out["signals"][0]["source_url"] == RECORD
    assert out["contradictions"][0]["source_b"] == RECORD
    assert RECORD in out["sources_used"]


def test_empty_board_gets_code_written_hiring_status_and_loses_no_hiring_reasoning():
    p = parsed(
        hiring_signals=["No external job board data found", "Hiring data unavailable"],
        contradictions=[{"claim_a": "We're scaling fast", "source_a": "https://acme.dev",
                         "claim_b": "Zero job listings on Greenhouse, Lever and Ashby",
                         "source_b": "External Job Postings", "resolution": "x", "sales_implication": "y"}],
        sales_strategy={**parsed()["sales_strategy"],
                        "timing_assessment": "A round in March is a good sign. No open roles suggests a hiring freeze."},
    )
    out = gates(p)
    assert out["hiring_signals"][0].startswith("Hiring, not on a job board")
    assert "24 open roles" in out["hiring_signals"][0]
    assert len(out["hiring_signals"]) == 1
    assert out["contradictions"] == []
    assert out["sales_strategy"]["timing_assessment"] == "A round in March is a good sign."


def test_board_with_listings_keeps_model_hiring_signals():
    p = parsed(hiring_signals=["31 roles on Ashby, mostly sales"])
    out = gates(p, board_has_listings=True)
    assert out["hiring_signals"] == ["31 roles on Ashby, mostly sales"]


def test_inconsistent_record_drops_headcount_claims_but_keeps_funding():
    p = parsed(signals=[
        {"signal": "Headcount grew 406% by role", "implication": "x", "source_url": RECORD, "confidence": 0.7},
        {"signal": "Raised a $200M Series D in Jun 2025", "implication": "Budget.", "source_url": RECORD,
         "confidence": 0.9},
    ])
    out = gates(p, facts=facts(headcount_consistent=False), board_has_listings=True)
    assert [s["signal"] for s in out["signals"]] == ["Raised a $200M Series D in Jun 2025"]


def test_declining_record_keeps_board_based_contradiction():
    c = {"claim_a": "Growing fast", "source_a": "https://acme.dev", "claim_b": "Zero job listings",
         "source_b": "External Job Postings", "resolution": "x", "sales_implication": "y"}
    out = gates(parsed(contradictions=[c]),
                facts=facts(openings_count=0, headcount_growth_yoy=-22.0, headcount_growth_qoq=-4.0))
    assert out["hiring_signals"][0].startswith("Probably not hiring much")
    assert out["contradictions"] == [c]


class _FakeCompletions:
    def __init__(self, payload):
        self.payload, self.prompts = payload, []

    async def create(self, **kw):
        self.prompts.append(kw["messages"][-1]["content"])
        content = json.dumps(self.payload if kw["response_format"]["type"] == "json_schema"
                             else {"contradictions": []})

        class R:
            usage = None
            choices = [type("C", (), {"message": type("M", (), {"content": content})()})()]
        return R()


def _fake_client(monkeypatch, payload):
    comp = _FakeCompletions(payload)
    client = type("Client", (), {"chat": type("Chat", (), {"completions": comp})()})()
    monkeypatch.setattr(engine, "AsyncOpenAI", lambda **kw: client)
    return comp


def test_synthesis_drops_wrong_job_board_before_the_model_sees_it(monkeypatch):
    comp = _fake_client(monkeypatch, parsed(hiring_signals=["Hiring data unavailable"]))
    jobs = src(SourceType.JOBS, "https://boards.greenhouse.io/acme",
               "Total open positions: 1\n- Property Manager, Austin")
    record = src(SourceType.COMPANY_DATA, RECORD, f"Citation: {RECORD}\nHeadcount: about 120", data=facts())
    intel = asyncio.run(engine.synthesize_intelligence(
        domain="acme.dev",
        website_result=src(SourceType.WEBSITE, "https://acme.dev", "Acme builds deploy tooling."),
        news_result=src(SourceType.NEWS, "", fetched=False),
        github_result=src(SourceType.GITHUB, "", fetched=False),
        jobs_result=jobs, company_data_result=record,
    ))
    prompt = comp.prompts[0]
    assert "Property Manager" not in prompt
    assert "No external job board data found" in prompt
    assert "Headcount: about 120" in prompt
    assert isinstance(intel, CompanyIntelligence)
    assert intel.ignored_sources == ["jobs"]
    assert intel.hiring_signals[0].startswith("Hiring, not on a job board")


def test_synthesis_without_record_is_unchanged(monkeypatch):
    comp = _fake_client(monkeypatch, parsed(hiring_signals=["31 roles on Ashby"]))
    intel = asyncio.run(engine.synthesize_intelligence(
        domain="acme.dev",
        website_result=src(SourceType.WEBSITE, "https://acme.dev", "Acme."),
        news_result=src(SourceType.NEWS, "", fetched=False),
        github_result=src(SourceType.GITHUB, "", fetched=False),
    ))
    assert "COMPANY RECORD (Crustdata" not in comp.prompts[0]
    assert intel.hiring_signals == ["31 roles on Ashby"]
    assert intel.ignored_sources == []


def test_sales_pipeline_passes_the_record_and_reports_sources(monkeypatch):
    monkeypatch.delenv("CRUSTDATA_DISABLED")
    monkeypatch.setenv("CRUSTDATA_API_KEY", "test")
    record = src(SourceType.COMPANY_DATA, RECORD, "record", data=facts())

    async def fake_fetch(domain, seller=None):
        return main.FetchedSources(
            website=src(SourceType.WEBSITE, "https://acme.dev", "Acme."),
            news=None, github=None, jobs=None, community=None, reviews=None,
            company_data=record,
        )

    seen = {}

    async def fake_synth(**kw):
        seen.update(kw)
        return CompanyIntelligence(**parsed())

    monkeypatch.setattr(main, "_fetch_sources", fake_fetch)
    monkeypatch.setattr(main, "synthesize_intelligence", fake_synth)
    result = asyncio.run(main._run_analysis("acme.dev"))
    assert seen["company_data_result"] is record
    assert result.sources_checked["company_data"] is True


def test_stage_comes_from_the_latest_equity_round():
    lp = {"type": "Series D", "amount_usd": 250e6, "date": "2026-01-28"}
    out = gates(parsed(stage="Late-stage"), facts=facts(latest_primary_round=lp), board_has_listings=True)
    assert out["stage"] == "Series D, $250M in Jan 2026"
    kept = gates(parsed(stage="Series D, $250M (Jan 2026)"), facts=facts(latest_primary_round=lp),
                 board_has_listings=True)
    assert kept["stage"] == "Series D, $250M (Jan 2026)"
    public = gates(parsed(stage="Public"), facts=facts(latest_primary_round=lp, company_type="Public Company"),
                   board_has_listings=True)
    assert public["stage"] == "Public"


def test_contradictions_copied_from_prompt_examples_are_dropped():
    real = {"claim_a": "Trusted by 85,000 companies", "source_a": "https://ramp.com",
            "claim_b": "Trustpilot rating is 2.5/5 across 1,200 reviews", "source_b": "Customer Reviews",
            "resolution": "x", "sales_implication": "y"}
    p = {"contradictions": [
        {**real, "claim_b": "External job postings show zero AI/ML roles across 25+ listings"},
        {**real, "claim_b": "No customer testimonials, case studies, or press exist."},
        real,
    ]}
    engine._drop_prompt_example_contradictions(p)
    assert p["contradictions"] == [real]


def test_job_summary_reads_ai_roles_from_titles_when_descriptions_are_missing():
    from sources.jobs import _analyze_jobs
    jobs = [{"title": t, "department": d, "location": "San Francisco", "content": ""} for t, d in [
        ("Enterprise Account Executive", "Sales"), ("Director of Sales", "Sales"),
        ("Senior Research Engineer", "Research"), ("Engineering Manager, Agent Orchestration", "Agent Platform"),
        ("Product Designer", "Design"), ("Strategic Account Director", "Sales"),
    ]]
    out = _analyze_jobs(jobs, "Ashby")
    assert "No AI/ML technologies" not in out
    assert "AI-related roles or teams: 2 of 6" in out
    assert "Technologies in job descriptions: go" not in out


def test_job_summary_does_not_claim_no_ai_without_descriptions():
    from sources.jobs import _analyze_jobs
    jobs = [{"title": f"Account Executive {i}", "department": "Sales", "location": "NYC", "content": ""}
            for i in range(8)]
    out = _analyze_jobs(jobs, "Ashby")
    assert "No AI/ML technologies" not in out
    assert "descriptions were not available" in out


def test_board_with_listings_never_says_hiring_data_unavailable(monkeypatch):
    _fake_client(monkeypatch, parsed(hiring_signals=["Hiring data unavailable - company likely uses enterprise ATS platforms"]))
    jobs = src(SourceType.JOBS, "https://jobs.ashbyhq.com/acme",
               "Source: Ashby job board\nTotal open positions: 25\n- Account Executive")
    intel = asyncio.run(engine.synthesize_intelligence(
        domain="acme.dev",
        website_result=src(SourceType.WEBSITE, "https://acme.dev", "Acme."),
        news_result=src(SourceType.NEWS, "", fetched=False),
        github_result=src(SourceType.GITHUB, "", fetched=False),
        jobs_result=jobs,
    ))
    assert intel.hiring_signals == ["25 open roles on the Ashby job board"]


def test_record_text_leaves_out_the_noisy_one_month_change():
    from sources import crustdata
    text = crustdata.format_company_record("acme.dev", {
        "headcount_total": 120, "headcount_growth_mom": -31.0, "headcount_growth_qoq": 4.0,
        "headcount_growth_6m": 8.0, "headcount_growth_yoy": 20.0, "headcount_growth_2y": 50.0,
    })
    assert "1 month" not in text and "-31" not in text
    assert "over 3 months" in text and "over 12 months" in text


def test_failed_github_lookup_is_not_evidence(monkeypatch):
    comp = _fake_client(monkeypatch, parsed(
        signals=[{"signal": "No public GitHub repositories", "implication": "x", "source_url": "GitHub", "confidence": 0.5},
                 {"signal": "Raised a Series E", "implication": "Budget.", "source_url": RECORD, "confidence": 0.9}],
        contradictions=[{"claim_a": "Open source analytics", "source_a": "https://acme.dev",
                         "claim_b": "There is no GitHub presence to support it", "source_b": "GitHub",
                         "resolution": "x", "sales_implication": "y"}],
    ))
    intel = asyncio.run(engine.synthesize_intelligence(
        domain="acme.dev",
        website_result=src(SourceType.WEBSITE, "https://acme.dev", "Acme."),
        news_result=src(SourceType.NEWS, "", fetched=False),
        github_result=src(SourceType.GITHUB, "https://github.com/acme", "", fetched=False),
    ))
    assert "GitHub data unavailable" in comp.prompts[0]
    assert [s.signal for s in intel.signals] == ["Raised a Series E"]
    assert intel.contradictions == []


def test_some_ai_roles_are_not_a_contradiction(monkeypatch):
    _fake_client(monkeypatch, parsed(
        contradictions=[{"claim_a": "AI-powered error monitoring", "source_a": "https://acme.dev",
                         "claim_b": "Only 3 out of 25 external job postings mention AI-related roles",
                         "source_b": "External Job Postings (Ashby)", "resolution": "x", "sales_implication": "y"}],
        sales_strategy={**parsed()["sales_strategy"],
                        "recommended_angle": "Lead with speed. Their limited AI hiring suggests a gap."},
    ))
    jobs = src(SourceType.JOBS, "https://jobs.ashbyhq.com/acme",
               "Source: Ashby job board\nTotal open positions: 25\nNotable patterns:\n"
               "  - AI-related roles or teams: 3 of 25 (e.g. ML Engineer)")
    intel = asyncio.run(engine.synthesize_intelligence(
        domain="acme.dev",
        website_result=src(SourceType.WEBSITE, "https://acme.dev", "Acme."),
        news_result=src(SourceType.NEWS, "", fetched=False),
        github_result=src(SourceType.GITHUB, "https://github.com/acme", "repos", fetched=True),
        jobs_result=jobs,
    ))
    assert intel.contradictions == []
    assert intel.sales_strategy.recommended_angle == "Lead with speed."


def test_board_without_ai_roles_keeps_the_contradiction(monkeypatch):
    c = {"claim_a": "AI-first", "source_a": "https://acme.dev",
         "claim_b": "None of 25 job descriptions mention AI or ML", "source_b": "External Job Postings (Greenhouse)",
         "resolution": "x", "sales_implication": "y"}
    _fake_client(monkeypatch, parsed(contradictions=[c]))
    jobs = src(SourceType.JOBS, "https://boards.greenhouse.io/acme",
               "Source: Greenhouse job board\nTotal open positions: 25\nNotable patterns:\n"
               "  - No AI/ML technologies mentioned across any job descriptions")
    intel = asyncio.run(engine.synthesize_intelligence(
        domain="acme.dev",
        website_result=src(SourceType.WEBSITE, "https://acme.dev", "Acme."),
        news_result=src(SourceType.NEWS, "", fetched=False),
        github_result=src(SourceType.GITHUB, "https://github.com/acme", "repos", fetched=True),
        jobs_result=jobs,
    ))
    assert len(intel.contradictions) == 1


def test_github_top_repos_come_from_search_not_the_ignored_sort(monkeypatch):
    from sources import github

    class Resp:
        def __init__(self, data, status=200):
            self._data, self.status_code = data, status
        def json(self):
            return self._data

    listing = [{"id": i, "name": n, "stargazers_count": s, "fork": f}
               for i, (n, s, f) in enumerate([("throwaway-poc", 0, False), ("example", 36, False),
                                              ("forked-lib", 900, True), ("main-sdk", 995, False)])]
    calls = []

    async def fake_get(url, client, **kw):
        calls.append(url)
        if url.endswith("/search/repositories"):
            return Resp({"items": [{"id": 99, "name": "react-email", "stargazers_count": 20056}]})
        return Resp(listing)

    monkeypatch.setattr(github, "_github_get", fake_get)
    repos = asyncio.run(github._get_top_repos("acme", None))
    names = [r["name"] for r in repos]
    assert names[0] == "react-email"
    assert "forked-lib" not in names

    async def search_down(url, client, **kw):
        return Resp({}, 403) if url.endswith("/search/repositories") else Resp(listing)

    monkeypatch.setattr(github, "_github_get", search_down)
    names = [r["name"] for r in asyncio.run(github._get_top_repos("acme", None))]
    assert names[:2] == ["main-sdk", "example"]
