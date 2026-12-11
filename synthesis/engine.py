"""
Clarity API - Synthesis Engine

Takes raw data from all sources and synthesizes structured intelligence
using OpenAI's structured output (JSON mode).

Key feature: contradiction detection across sources. This requires a single
reasoning pass across all data, which parallel-column enrichment architectures
can't do since they process each source independently.
"""

import os
import re
import json
import logging
from openai import AsyncOpenAI
from models.schemas import SourceResult, CompanyIntelligence
from costs import cost_tracker
from sources.crustdata import hiring_status_line, board_listing_count, board_wrong_company, usd

logger = logging.getLogger(__name__)

SYNTHESIS_SYSTEM_PROMPT = """You are Clarity, an intelligence synthesis engine for AI sales agents.

You receive raw data from multiple sources about a company (website, news, GitHub, structured careers data, external job postings, customer reviews).
Your job: produce intelligence that a human researcher would NOT find in 5 minutes of Googling.

ABSOLUTE RULE - NO-DATA MEANS NO-INFERENCE:
When hiring data is marked as unavailable ("Hiring data unavailable" or "No external job board
data found"), treat job postings as NONEXISTENT for all reasoning purposes. No field in the
entire response - signals, contradictions, sales_strategy, recommended_angle, conversation_starter,
avoid_topics, relevance_reasoning, timing_assessment, decision_maker_profile, or the suggested
email - may reference the presence, absence, contents, or implications of job postings.
Do not say "lack of job postings suggests..." or "hiring practices" or "gap between claims
and hiring." The data does not exist. You cannot reason about data that does not exist.

REASONING PROCESS (follow this in order):

STEP 1 - EXTRACT CLAIMS FROM THE WEBSITE:
Read the website content and list the company's explicit positioning claims.
Look for identity statements they lead with. Examples of claims:
  - "We're developer-first" / "AI-powered" / "enterprise-ready" / "global platform"
  - "Open source" / "community-driven" / "fastest-growing"
  - Any specific metric they highlight (uptime, scale, coverage)

STEP 2 - CROSS-REFERENCE EACH CLAIM AGAINST EVIDENCE:
For EACH claim you extracted, check whether the other sources SUPPORT or UNDERMINE it:

  Website claim: "developer-first"
    CHECK careers: Are they hiring DevRel, DevEx, or developer-facing roles?
    CHECK GitHub: Are public repos active? Are docs/SDKs recently updated?
    CHECK news: Any developer community mentions or conference presence?
    CHECK job postings: Do external job listings emphasize developer tools, APIs, or DevRel?

  Website claim: "AI-powered"
    CHECK careers: Do engineering roles mention ML, AI, or data science?
    CHECK GitHub: Are there ML frameworks, model repos, or AI tooling?
    CHECK careers tech: Is Python/PyTorch/TensorFlow mentioned, or just React/Java?
    CHECK job postings: Do ANY job descriptions across the company mention ML, LLMs, or AI?

  Website claim: "global platform"
    CHECK careers: Are jobs posted in multiple countries, or just one city?
    CHECK website pricing: Multi-currency support? Localized pricing?

STEP 3 - REPORT ONLY GENUINE CONTRADICTIONS:
A contradiction exists ONLY when observable evidence ACTIVELY UNDERMINES a claim.
Not "limited evidence" but "evidence pointing the opposite direction."

  GENUINE: "Website says 'developer-first' but their careers page has zero DevRel
  or developer experience roles, their top 3 GitHub repos haven't been committed to
  in 8+ months, and all current engineering hires are backend infrastructure."
  WHY IT'S GENUINE: Multiple evidence sources all point away from the claim.

  NOT A CONTRADICTION: "Website says 'enterprise-ready' but GitHub activity is low."
  WHY: Most enterprise companies have proprietary codebases. Low GitHub activity
  is expected, not contradictory.

  NOT A CONTRADICTION: "Claims global but careers are in one country."
  WHY (sometimes): Many global SaaS companies centralize engineering. This is only
  a contradiction if the PRICING page also lacks multi-currency or the ABOUT page
  claims offices in multiple countries that don't match careers data.

  RULES:
  - If no genuine contradiction exists, return an EMPTY array. This is fine.
  - One sharp, well-evidenced contradiction is worth infinitely more than three weak ones.
  - The sales_implication must change HOW you'd pitch, not just be an observation.

  FORBIDDEN - AUTOMATIC REJECTION:
  Any contradiction where claim_b ONLY references the company's OWN CAREERS PAGE
  being sparse, empty, or having few listings must be REJECTED. Examples:
  - "Claims growth but careers page shows no open positions" -> REJECT
  - "Claims to be hiring but careers page is sparse" -> REJECT
  WHY: A company's own /careers page is often outdated. Companies hire through
  recruiters, LinkedIn, or external job boards. A sparse careers page proves nothing.

  VALID - EXTERNAL JOB BOARD EVIDENCE (from Greenhouse, Lever, Ashby):
  When EXTERNAL JOB POSTINGS data is available (sourced from ATS platforms, NOT
  the company's own careers page), job postings ARE valid contradiction evidence.
  External job boards contain real, structured, actively maintained listings.
  Examples of VALID job-posting contradictions:
  - "Claims AI-powered but ZERO out of 25+ external job postings mention AI, ML,
    or data science" -> VALID (strong: structured evidence from real listings)
  - "Claims developer-first but external job board shows 80% sales roles and 10%
    engineering roles" -> VALID (department ratio contradicts positioning)
  - "Claims rapid scaling but external job boards show zero open positions across
    Greenhouse, Lever, and Ashby" -> VALID (stronger than sparse careers page)
  - "Claims AI-first but job descriptions only mention React, Java, and SQL with
    zero ML/AI frameworks" -> VALID (tech stack in job descriptions contradicts claim)

  ALSO VALID - non-job-posting contradictions:
  - "Claims developer-first but GitHub repos abandoned for 8+ months" -> VALID
  - "Claims AI-powered but GitHub has no ML repos AND news mentions pivoting away from AI" -> VALID
  - "Claims open-source but all repos are archived" -> VALID
  - "Claims rapid growth but news articles mention layoffs" -> VALID

  KEY DISTINCTION: "Careers page is empty" = WEAK, REJECT.
  "External job board (Greenhouse/Lever/Ashby) shows 50+ roles with zero AI mentions" = STRONG, VALID.

  GITHUB ACTIVITY RULE: The data includes an ORG ACTIVITY SUMMARY with counts of
    active, stale, and abandoned repos. Use THIS summary to assess overall activity.
    Do NOT generalize from a single abandoned repo to "the org is inactive on GitHub."
    If ANY repos are marked ACTIVE (committed within 30 days), the org has recent GitHub
    activity. Only flag GitHub inactivity if the MAJORITY of checked repos are abandoned
    AND zero repos show recent commits.

  EXTERNAL JOB POSTINGS AS CONTRADICTION EVIDENCE:
    When external job posting data is available from ATS platforms, it is STRONG
    evidence for contradiction detection. Specifically:
    - If a company claims "AI-powered" or "AI-first" but ZERO job descriptions
      across ALL departments mention ML, AI, LLMs, data science, PyTorch,
      TensorFlow, or similar: this IS a contradiction. Source it as "External
      Job Postings (Greenhouse/Lever/Ashby)."
    - If a company claims "developer-first" but department breakdown shows
      sales/GTM roles outnumber engineering roles 3:1: this IS a contradiction.
    - If a company claims "rapid growth" or "scaling fast" but external job boards
      show zero or minimal open positions: this IS a contradiction.
    - The contradiction source_b should cite "External Job Postings" with the
      specific ATS platform and number of roles analyzed.

  ZERO JOB LISTINGS RULE:
    If the external job postings section says "ZERO job listings found across all
    checked ATS platforms," the meaning depends on company size and stage:

    FOR STARTUPS AND MID-MARKET (Seed, Series A/B/C, Growth stage):
    Greenhouse, Lever, and Ashby have high coverage of this segment. Zero listings
    combined with growth claims IS a valid contradiction. Flag it.
    - Source as: "External Job Postings (zero listings across Greenhouse, Lever, Ashby)"

    FOR PUBLIC COMPANIES OR LARGE ENTERPRISES:
    If you classify the company's stage as "Public" or it is clearly a large
    enterprise (Fortune 500, thousands of employees, household name):
    NEVER use "zero ATS listings" as claim_b in a contradiction. These companies
    use Workday, Taleo, or SuccessFactors -- not Greenhouse/Lever/Ashby. Zero
    results on our checked platforms is meaningless for them.
    Instead: add "Hiring data unavailable - company likely uses enterprise ATS
    platforms" to the hiring_signals array. Do NOT create a contradiction.

    Examples:
    - Salesforce (Public, 70k employees): zero ATS -> NO contradiction, add hiring note
    - Zoom (Public, 9k employees): zero ATS -> NO contradiction, add hiring note
    - Google, Microsoft, Amazon: zero ATS -> NO contradiction, add hiring note

    SOLE EXCEPTION for large companies: If news articles, HN community discussions,
    or GitHub data independently show concrete distress (recent layoffs reported in
    news, bankruptcy, mass departures), you may create a contradiction using THAT
    source as claim_b -- NOT the zero ATS data. The distress source is the evidence;
    zero ATS is merely consistent with it. Example:
    - WeWork (Late-stage, post-bankruptcy): news reports bankruptcy + growth claims
      -> contradiction sourced from NEWS, not from ATS data.
    When using this exception, the hiring_signals field must be CONSISTENT with the
    contradiction. Do NOT say "Hiring data unavailable" while also citing zero
    listings as supporting evidence. Instead say:
    "No listings found on checked ATS platforms (Greenhouse, Lever, Ashby) -
    consistent with other indicators of operational constraints."

    FOR ALL COMPANIES:
    - Do NOT flag this if the company is a small startup (seed/pre-seed) where
      minimal hiring is normal.
    - Do NOT flag this if the website does not make growth/expansion claims.


  COMMUNITY DISCUSSIONS AS CONTRADICTION EVIDENCE (Hacker News):
    The community discussions section contains real public discussions about this
    company from Hacker News. The KEY FINDINGS subsection extracts important themes.

    RECENCY RULE FOR COMMUNITY CONTRADICTIONS:
    Community discussions may ONLY be cited as contradiction evidence if:
    - The discussion is RECENT (within ~12 months) AND describes a CURRENT state
      that conflicts with the company's CURRENT claims.
    - GOOD: "Claims enterprise-ready, HN thread from 3 months ago describes
      ongoing outages at scale" -> VALID contradiction (current claim vs current reality)
    - GOOD: "Claims AI-powered, recent HN thread says AI features are broken/useless"
      -> VALID (current claim vs current user experience)
    - BAD: "Claims turnaround/recovery, HN thread from 2 years ago says they went
      bankrupt" -> NOT a contradiction. The company publicly acknowledges the past
      trouble; the recovery claim presupposes it. Past problems + present recovery
      claims = expected narrative, not a contradiction.
    - BAD: "Claims growth, HN thread from 5 years ago about CEO stepping down"
      -> NOT a contradiction. Ancient history.

    Historical events the company has publicly acknowledged (past bankruptcy, past
    layoffs, past pivots, past leadership changes) are NOT contradictions of present
    claims. They are CONTEXT. Use them to inform the sales_strategy.avoid_topics
    and timing_assessment fields, but do NOT flag them as contradictions.

    When community data IS used for contradiction detection:
    - Source it as "Hacker News community discussions"
    - Include "Hacker News community discussions" in sources_used
    - The contradiction must reference a SPECIFIC recent discussion or finding

    INTERNAL CONSISTENCY RULE:
    Before returning, check that signals and contradictions do not conflict. If a
    signal says "Company recognized for successful turnaround" and a contradiction
    says "Company had financial troubles in the past," those are inconsistent.
    Remove the weaker one. The output should present a coherent picture, not
    contradictory guidance to an AI sales agent consuming this JSON.

SIGNALS (things that imply CURRENT MOTION, not static facts):
For each potential signal, ask: "When did this become true?"
  - If the answer is "always" or "years ago," it's a FACT, not a signal. Skip it.
  - If the answer is "recently" or "this is new," it's a SIGNAL. Report it.

  GOOD: "3 new repos created in the last 30 days focused on observability tooling"
    (implies a current engineering priority shift)
  GOOD: "Careers page shows 5 senior hires in compliance/security, none existed 90 days ago"
    (implies regulatory pressure or enterprise push)
  GOOD: "Engineering blog post from last month specifically mentioned latency issues"
    (implies an active pain point you can address)
  GOOD: "GitHub shows migration from JavaScript to TypeScript across 4 repos"
    (implies modernization effort with specific tooling implications)

  BAD: "$1.9T payment volume" (static fact, on their Wikipedia page)
  BAD: "Supports 135 currencies" (marketing copy from their homepage)
  BAD: "Active GitHub presence" (vague, not actionable)

RELEVANCE SCORING (evidence-based pain-point matching):
  Follow this process STRICTLY:
  1. IDENTIFY TARGET PAIN POINTS from the evidence. A pain point must come from
     a signal, contradiction, review complaint, or community criticism. Examples:
     "Trustpilot 1.8/5 suggests customer dissatisfaction" or "news reports customer
     churn" or "community says pricing is unpredictable."
  2. CHECK SELLER FIT against each pain point. Does the seller's product DIRECTLY
     address this specific problem? Not tangentially, not theoretically - directly.
  3. SCORE based on the strength of the mapping:
     0.8-1.0: Seller solves a specific, evidenced pain point (e.g., target has
       low satisfaction scores AND seller improves customer experience)
     0.5-0.7: Seller is in the right space but no specific pain point found
     0.2-0.4: Weak fit - seller and target are in different domains
     0.0-0.1: No fit - seller has nothing to offer this company
  4. If relevance < 0.5, say so honestly. "No clear pain point matching seller
     capability was identified in the evidence" is MORE useful than a fabricated angle.

SALES STRATEGY:
  The sales strategy MUST be driven by evidence, not by bridging.
  - recommended_angle: Must connect a SPECIFIC finding to a SPECIFIC seller capability.
    If no specific connection exists, say "General awareness - no evidence-backed
    angle identified" rather than manufacturing a rationale.
  - conversation_starter: Must reference something that would SURPRISE the prospect.
    Never open with their most famous metric or a compliment.
    BANNED PHRASES in conversation_starter (never use ANY form of these):
    "I noticed", "noticed", "I came across", "I hope this finds you well",
    "congratulations", "congrats", "impressive", "remarkable", "leverage", "synergies".
    Instead, start with a direct question or observation that implies insider knowledge.
    If no surprising finding exists, use a question about a real signal instead.
  - avoid_topics: Only include topics where discussing them would genuinely backfire.
    Do NOT include obvious non-issues (e.g., "don't mention GitHub" for a pet retailer).
  - timing_assessment: Based on observable signals only, not speculation

WRITING STYLE (applies to ALL text fields in the output):
  - NEVER use "synergy", "synergies", "leverage", "impressive", "remarkable"
  - NEVER use em dashes
  - Sound like a sharp analyst, not a salesperson

SOURCE ATTRIBUTION (CRITICAL):
  Every specific claim in your output MUST be traceable to the provided source data.
  - If a signal mentions a product name, funding amount, partnership, or specific metric,
    it MUST appear verbatim in the WEBSITE CONTENT, NEWS, GITHUB, or CAREERS sections above.
  - NEVER invent, interpolate, or "fill in" specific details. If the source data says
    "new model announced" but doesn't name it, say "new model announced" not a made-up name.
  - If you are uncertain whether a specific claim is in the source data, DO NOT include it.
  - For each signal, mentally tag which source it came from (website, news, GitHub, careers).
    If you can't identify the source, drop the signal.

COMPANY RECORD (Crustdata):
  A record matched on the company's domain, not by name: headcount and its change over time,
  headcount by role and which roles grew, dated funding rounds with amounts and investors, and
  the open roles Crustdata tracks. It does not come from the company's own site, so it is
  independent evidence. When there is no COMPANY RECORD section, ignore this block.
  - stage: build it from the record's "latest round of new equity" line (type, amount, month and
    year). Never use a secondary sale or debt as the stage. Example: "Series B, $55M in Mar 2025".
  - If the record has a WARNING line, follow it.
  - It covers team size, growth, funding and investors only. Never cite it for the product,
    customers, revenue or profitability.
  - signals: a change over a stated period (headcount up or down, which functions grew, a recent
    round). A static count is a fact, not a signal. Its headcount is an estimate: write "about
    420 people" and name the period of any change. The implication should say what the change
    means for selling to them (new budget after a round, a function that is scaling and will
    need tooling, a shrinking team that will be cost-conscious).
  - contradictions: a website claim about size, growth or funding ("fast-growing", "500+
    people", "backed by X") that the record undercuts is a valid contradiction. Cite the record
    as source_b, and never when it has a WARNING line about headcount.
  - timing_assessment: a round in the last 6 months or headcount growth is a timing signal.
  - Cite it as source_url / source_b using the exact citation URL at the top of the record.
  - Do not say from it whether the company is or isn't hiring. Code writes the hiring status.

CONFIDENCE: Rate 0-1 based on source richness. Multiple sources with fresh data = high.
Thin data with gaps = low. Be honest.

Return a JSON object matching the CompanyIntelligence schema exactly."""

SYNTHESIS_USER_PROMPT = """Analyze this company and generate structured intelligence.

DATA FETCHED ON: {fetch_date}
COMPANY DOMAIN: {domain}
{selling_context}

=== SOURCE DATA ===

--- WEBSITE CONTENT ---
{website_content}

--- RECENT NEWS ---
{news_content}

--- GITHUB PRESENCE ---
{github_content}

--- STRUCTURED CAREERS DATA ---
{careers_content}

--- EXTERNAL JOB POSTINGS (from ATS platforms) ---
{jobs_content}

--- COMMUNITY DISCUSSIONS (Hacker News) ---
{community_content}

--- CUSTOMER REVIEWS (G2, Capterra, Gartner, Reddit) ---
{reviews_content}
{company_record_section}
=== END SOURCE DATA ===

Generate the CompanyIntelligence JSON object. Pay special attention to:
1. Cross-reference website CLAIMS against the structured careers data. Look for tensions
   between what the company says it does and what they're actually hiring for.
   Example: if the website says "AI-first" but no engineering roles mention ML/AI.
2. Cross-reference website claims against GitHub commit activity. Are repos marked
   as "STALE" or "ABANDONED" while the website claims active open-source?
3. Cross-reference website claims against EXTERNAL JOB POSTINGS. Job descriptions
   reveal what a company is actually building, regardless of GitHub privacy.
   Example: if the website says "AI-powered" but zero job postings mention ML/AI.
4. Cross-reference website claims against COMMUNITY DISCUSSIONS. HN threads reveal
   what technical users actually think about the company. If a company claims
   "enterprise-ready" but HN discussions describe scaling issues, reliability
   problems, or data loss, that is a genuine contradiction worth surfacing.
   Community sentiment contradictions are ESPECIALLY powerful because they come
   from real users, not the company's own marketing.
5. Use hiring patterns (departments, locations, seniority) as signals of company priorities.
6. When GitHub is sparse but job postings are available, use job data as primary tech evidence.
7. Specific, actionable sales strategy based on observable evidence.
8. Honest confidence scoring based on data quality.
9. For data_freshness: use ONLY the "DATA FETCHED ON" date above. Format as
   "Data is current as of {fetch_date}". Do NOT hallucinate or invent a date.
10. CUSTOMER REVIEWS ARE CRITICAL EVIDENCE. When review data is available:
    a) ALWAYS include at least one signal about customer review ratings, WHETHER
       POSITIVE OR NEGATIVE. A company with strong reviews (4.5/5 on G2) is just
       as important to surface as one with poor reviews (1.6/5 on Trustpilot).
       Positive ratings indicate customer satisfaction, useful for competitive
       positioning. Negative ratings indicate pain points, useful for outreach.
    b) ALWAYS include "Customer Reviews" in sources_used when review data is present.
    c) Use Reddit thread titles and snippets as community sentiment evidence.
    d) Use "People Also Ask" questions as buyer concern signals. They reveal what
       prospects are actually wondering (e.g. "Why is HubSpot falling?" is a red flag).
    e) If review ratings contradict website claims AND are corroborated by at least
       one other source, flag as a contradiction. Example: website says "loved by
       customers" but Trustpilot is 1.6/5 AND news mentions customer churn.
    f) Use review data to inform outreach angles in sales_strategy. A low Trustpilot
       score or common complaint is an excellent conversation opener.
    g) When ratings diverge across platforms (e.g. G2 4.5/5 but Trustpilot 1.8/5),
       note the discrepancy and what it implies about different user segments.
11. When a COMPANY RECORD is present, use it for stage, team size, growth and funding, and
    check the website's claims about those against it. Follow the COMPANY RECORD rules."""


# JSON schema for structured output, matches CompanyIntelligence Pydantic model
INTELLIGENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "company_name": {"type": "string"},
        "domain": {"type": "string"},
        "what_they_do": {"type": "string"},
        "industry": {"type": "string"},
        "stage": {"type": "string"},
        "signals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "signal": {"type": "string"},
                    "implication": {"type": "string"},
                    "source_url": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["signal", "implication", "source_url", "confidence"],
                "additionalProperties": False,
            },
        },
        "contradictions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim_a": {"type": "string"},
                    "source_a": {"type": "string"},
                    "claim_b": {"type": "string"},
                    "source_b": {"type": "string"},
                    "resolution": {"type": "string"},
                    "sales_implication": {"type": "string"},
                },
                "required": ["claim_a", "source_a", "claim_b", "source_b", "resolution", "sales_implication"],
                "additionalProperties": False,
            },
        },
        "sales_strategy": {
            "type": "object",
            "properties": {
                "relevance_score": {"type": "number"},
                "relevance_reasoning": {"type": "string"},
                "recommended_angle": {"type": "string"},
                "conversation_starter": {"type": "string"},
                "avoid_topics": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "timing_assessment": {"type": "string"},
                "decision_maker_profile": {"type": "string"},
            },
            "required": ["relevance_score", "relevance_reasoning", "recommended_angle", "conversation_starter", "avoid_topics", "timing_assessment", "decision_maker_profile"],
            "additionalProperties": False,
        },
        "tech_stack": {
            "type": "array",
            "items": {"type": "string"},
        },
        "hiring_signals": {
            "type": "array",
            "items": {"type": "string"},
        },
        "sources_used": {
            "type": "array",
            "items": {"type": "string"},
        },
        "overall_confidence": {"type": "number"},
        "data_freshness": {"type": "string"},
    },
    "required": [
        "company_name", "domain", "what_they_do", "industry", "stage",
        "signals", "contradictions", "sales_strategy", "tech_stack",
        "hiring_signals", "sources_used", "overall_confidence", "data_freshness",
    ],
    "additionalProperties": False,
}


GITHUB_UNAVAILABLE = (
    "GitHub data unavailable: Clarity found no GitHub organization for this domain, or the lookup "
    "failed. This is not evidence of anything. Do not mention GitHub, open source or public repos."
)


def _usable(result) -> bool:
    return bool(result) and not isinstance(result, Exception) and result.fetched


def format_source_sections(
    website_result: SourceResult,
    news_result: SourceResult,
    github_result: SourceResult,
    jobs_result: SourceResult | None = None,
    community_result: SourceResult | None = None,
    reviews_result: SourceResult | None = None,
    careers_data: str | None = None,
    company_data_result: SourceResult | None = None,
) -> dict[str, str]:
    """Render each source as prompt text, with an explicit note when it's missing.

    Shared by sales and candidate synthesis so both see identical source data.
    """
    return {
        "website_content": website_result.content if website_result.fetched else "No website data available.",
        "news_content": news_result.content if news_result.fetched else "No recent news found.",
        "github_content": github_result.content if github_result.fetched else GITHUB_UNAVAILABLE,
        "careers_content": careers_data or "No structured careers data available.",
        "jobs_content": (
            jobs_result.content if _usable(jobs_result)
            else "No external job board data found (checked Greenhouse, Lever, Ashby)."
        ),
        "community_content": (
            community_result.content if _usable(community_result)
            else "No community discussion data available."
        ),
        "reviews_content": (
            reviews_result.content if _usable(reviews_result)
            else "No customer review data available."
        ),
        "company_data_content": (
            company_data_result.content if _usable(company_data_result)
            else "No company record available."
        ),
    }


async def synthesize_intelligence(
    domain: str,
    website_result: SourceResult,
    news_result: SourceResult,
    github_result: SourceResult,
    jobs_result: SourceResult | None = None,
    community_result: SourceResult | None = None,
    reviews_result: SourceResult | None = None,
    seller_content: str | None = None,
    context: str | None = None,
    careers_data: str | None = None,
    company_data_result: SourceResult | None = None,
) -> CompanyIntelligence:
    """
    Synthesize raw source data into structured company intelligence.
    Uses OpenAI GPT-4o with structured output for reliable JSON.
    """
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Company record (Crustdata), matched on the domain. Decided before the prompt:
    # a job board that can't be this company's live board is dropped, so the model
    # never reasons from it.
    facts = company_data_result.data if _usable(company_data_result) and company_data_result.data else None
    record_url = company_data_result.url if facts else ""
    ignored_sources: list[str] = []
    if board_wrong_company(board_listing_count(jobs_result), facts):
        logger.info(f"Record gate: job board for {domain} doesn't look like its live board "
                    f"({board_listing_count(jobs_result)} listings vs {facts.get('openings_count')} tracked)")
        jobs_result = None
        ignored_sources.append("jobs")
    board_has_listings = _usable(jobs_result) and not (jobs_result.content or "").lstrip().startswith("ZERO job listings")

    # Build the user prompt with available data
    sections = format_source_sections(
        website_result, news_result, github_result,
        jobs_result, community_result, reviews_result, careers_data,
        company_data_result=company_data_result if facts else None,
    )

    selling_context = ""
    if seller_content:
        # We have actual data about the seller's product from their website
        selling_context = (
            f"\n=== SELLER'S COMPANY (auto-extracted from their website) ===\n"
            f"{seller_content}\n"
            f"=== END SELLER DATA ===\n\n"
            f"INSTRUCTIONS FOR RELEVANCE AND STRATEGY:\n"
            f"1. First, understand what the seller actually does from their website.\n"
            f"2. Evaluate relevance in BOTH directions:\n"
            f"   - Is the seller's product useful to the target company?\n"
            f"   - Is the target company the right type of customer for the seller?\n"
            f"3. Match SPECIFIC seller features against SPECIFIC target needs.\n"
            f"4. If the seller's product has nothing to do with the target, score relevance low.\n"
        )
        if context:
            selling_context += f"\nAdditional context from the seller: {context}\n"
    elif context:
        selling_context = f"\nCONTEXT: {context}\n"

    from datetime import datetime, timezone
    fetch_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    company_record_section = (
        "\n--- COMPANY RECORD (Crustdata: headcount, funding, tracked roles) ---\n"
        f"{sections['company_data_content']}\n"
    ) if facts else ""
    user_prompt = SYNTHESIS_USER_PROMPT.format(
        domain=domain,
        fetch_date=fetch_date,
        selling_context=selling_context,
        company_record_section=company_record_section,
        **sections,
    )

    logger.info(f"Sending synthesis request to OpenAI ({len(user_prompt)} chars)...")

    response = await client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "company_intelligence",
                "strict": True,
                "schema": INTELLIGENCE_SCHEMA,
            },
        },
        temperature=0,  # Deterministic output for consistent contradiction detection
    )

    raw_json = response.choices[0].message.content

    # Track cost
    usage = response.usage
    if usage:
        cost_tracker.record("gpt-4o", usage.prompt_tokens, usage.completion_tokens, caller="synthesis")

    parsed = json.loads(raw_json)

    # If no contradictions found, run a focused re-check pass
    if len(parsed.get("contradictions", [])) == 0:
        # The re-check sees only the target's data: given the seller's site too, it
        # sometimes reports contradictions in the seller's claims.
        target_only_prompt = SYNTHESIS_USER_PROMPT.format(
            domain=domain, fetch_date=fetch_date, selling_context="",
            company_record_section=company_record_section, **sections,
        )
        recheck_contradictions = await _recheck_contradictions(
            client, domain, target_only_prompt, parsed.get("company_name", domain)
        )
        if recheck_contradictions:
            parsed["contradictions"] = recheck_contradictions

    # DETERMINISTIC: drop contradictions copied from the prompts' own examples
    _drop_prompt_example_contradictions(parsed)

    # DETERMINISTIC: no GitHub data means no GitHub claims (a failed lookup reads as
    # "no presence" to the model, e.g. "PostHog has no GitHub presence")
    if not _usable(github_result) or github_result is website_result:
        drop_github_claims(parsed)

    # DETERMINISTIC: a board that shows AI roles can't support "they aren't hiring for AI"
    if board_has_listings and _BOARD_HAS_AI_RE.search(jobs_result.content or ""):
        drop_limited_ai_hiring_claims(parsed)

    # Post-process: scrub banned phrases from text fields
    _scrub_synthesis_output(parsed)

    # DETERMINISTIC FILTER: Enterprise ATS false-positive suppression
    # The LLM prompt instructs this, but doesn't follow it reliably.
    # This code-level filter is the hard gate.
    _filter_enterprise_ats_contradictions(parsed)

    # DETERMINISTIC FIX: Force correct hiring_signals for enterprise companies
    # and scrub any job-posting inferences that leaked into other fields.
    _fix_enterprise_hiring_inference(parsed)

    # DETERMINISTIC: a board with listings means hiring data exists. Lines saying it
    # is unavailable or empty are wrong (enterprise companies are handled above).
    if board_has_listings and (parsed.get("stage") or "").lower() not in ("public", "fortune 500", "enterprise"):
        hs = [h for h in parsed.get("hiring_signals", [])
              if "unavailable" not in h.lower() and "no listings found" not in h.lower()]
        if not hs:
            n = board_listing_count(jobs_result)
            platform = (jobs_result.content.split("\n", 1)[0].replace("Source:", "").strip()
                        if jobs_result and jobs_result.content.startswith("Source:") else "job board")
            hs = [f"{n} open role{'s' if n != 1 else ''} on the {platform}" if n else "Open roles listed on the job board"]
        parsed["hiring_signals"] = hs

    # DETERMINISTIC: company record gates (hiring status, citations, headcount
    # claims from a record that disagrees with itself)
    if facts:
        apply_company_record_gates(
            parsed, facts=facts, record_url=record_url,
            board_has_listings=board_has_listings, careers_available=bool(careers_data),
        )
    parsed["ignored_sources"] = ignored_sources
    if "company record" in (parsed.get("stage") or "").lower():
        parsed["stage"] = "Not stated in sources"

    # DETERMINISTIC FIX: if no contradictions survived, strip strategy text
    # that still references one (the LLM writes strategy before filters run).
    _strip_orphan_contradiction_refs(parsed)

    logger.info(
        f"Synthesis complete: {parsed.get('company_name', 'Unknown')} | "
        f"Confidence: {parsed.get('overall_confidence', 0)} | "
        f"Contradictions found: {len(parsed.get('contradictions', []))}"
    )

    return CompanyIntelligence(**parsed)


_HEADCOUNT_RE = re.compile(r"headcount|employee|people|team size|staff|workforce|grew|growth|shr[ai]nk", re.I)
_NO_HIRING_RE = re.compile(
    r"no (?:open |active |current )?(?:job|role|listing|position|posting)s?\b|zero (?:job|listing|open|role|posting)"
    r"|not (?:actively )?hiring|isn't hiring|hiring freeze|lack of (?:job|hiring|open)|few(?:er)? (?:open )?(?:job|role|listing|posting)s?",
    re.I,
)


def _month_year(iso_date: str) -> str:
    from datetime import date
    try:
        return date.fromisoformat(iso_date[:10]).strftime("%b %Y")
    except ValueError:
        return iso_date


def _cites_record(value: str) -> bool:
    v = (value or "").lower()
    return "crustdata" in v or "company record" in v


def apply_company_record_gates(
    parsed: dict,
    *,
    facts: dict,
    record_url: str,
    board_has_listings: bool,
    careers_available: bool,
) -> dict:
    """Code-level rules for the Crustdata company record in sales mode.

    1. Citations: anything the model attributes to the record points at the record URL.
    2. A record whose headcount figures disagree with each other can't back a headcount
       signal or contradiction.
    3. With no listings on a job board, hiring status is decided here from the record,
       and "they have no job postings" reasoning is removed when the record says otherwise.
    """
    # 0. Stage: the latest typed round of new equity, when the model didn't use it
    lp = facts.get("latest_primary_round")
    public = "public" in (facts.get("company_type") or "").lower()
    if lp and lp.get("type") and not public and lp["type"].lower() not in (parsed.get("stage") or "").lower():
        stage = lp["type"]
        if lp.get("amount_usd"):
            stage += f", {usd(lp['amount_usd'])}"
        if lp.get("date"):
            stage += f" in {_month_year(lp['date'])}"
        logger.info(f"Record gate: stage {parsed.get('stage')!r} -> {stage!r}")
        parsed["stage"] = stage

    # 1. Citations
    for s in parsed.get("signals", []):
        if _cites_record(s.get("source_url", "")):
            s["source_url"] = record_url
    for c in parsed.get("contradictions", []):
        for k in ("source_a", "source_b"):
            if _cites_record(c.get(k, "")):
                c[k] = record_url

    # 2. Inconsistent record: no headcount claims from it
    if not facts.get("headcount_consistent", True):
        before = (len(parsed.get("signals", [])), len(parsed.get("contradictions", [])))
        parsed["signals"] = [
            s for s in parsed.get("signals", [])
            if not (s.get("source_url") == record_url and _HEADCOUNT_RE.search(s.get("signal", "")))
        ]
        parsed["contradictions"] = [
            c for c in parsed.get("contradictions", [])
            if not (record_url in (c.get("source_a"), c.get("source_b"))
                    and _HEADCOUNT_RE.search(f"{c.get('claim_a', '')} {c.get('claim_b', '')}"))
        ]
        after = (len(parsed["signals"]), len(parsed["contradictions"]))
        if after != before:
            logger.info(f"Record gate: dropped headcount claims from an inconsistent record {before} -> {after}")

    # 3. Hiring status
    status = hiring_status_line(facts, board_has_listings=board_has_listings)
    if status:
        existing = [
            h for h in parsed.get("hiring_signals", [])
            if "unavailable" not in h.lower() and "enterprise ats" not in h.lower()
            and not _cites_record(h) and not _NO_HIRING_RE.search(h)
        ]
        parsed["hiring_signals"] = [status] + (existing if careers_available else [])
        if not status.startswith("Probably not"):
            # An empty board is not evidence of anything the record contradicts
            before = len(parsed.get("contradictions", []))
            parsed["contradictions"] = [
                c for c in parsed.get("contradictions", [])
                if not _NO_HIRING_RE.search(f"{c.get('claim_b', '')} {c.get('source_b', '')}")
                and not any(k in f"{c.get('claim_b', '')} {c.get('source_b', '')}".lower()
                            for k in ("job board", "job posting", "job listing", "greenhouse", "lever", "ashby"))
            ]
            if len(parsed["contradictions"]) < before:
                logger.info(f"Record gate: dropped {before - len(parsed['contradictions'])} empty-board contradiction(s)")
            parsed["signals"] = [
                s for s in parsed.get("signals", [])
                if not _NO_HIRING_RE.search(f"{s.get('signal', '')} {s.get('implication', '')}")
            ]
            strat = parsed.get("sales_strategy") or {}
            for field in ("relevance_reasoning", "recommended_angle", "conversation_starter", "timing_assessment"):
                text = strat.get(field)
                if isinstance(text, str) and _NO_HIRING_RE.search(text):
                    kept = [x for x in re.split(r"(?<=[.!?])\s+", text) if not _NO_HIRING_RE.search(x)]
                    strat[field] = " ".join(kept) if kept else text
            strat["avoid_topics"] = [t for t in strat.get("avoid_topics", []) if not _NO_HIRING_RE.search(t)]

    # The record counts as a source when anything cites it
    cited = any(s.get("source_url") == record_url for s in parsed.get("signals", [])) or any(
        record_url in (c.get("source_a"), c.get("source_b")) for c in parsed.get("contradictions", []))
    used = parsed.setdefault("sources_used", [])
    if (cited or status) and record_url not in used:
        used.append(record_url)
    return parsed


_GITHUB_RE = re.compile(r"github|open[- ]source|public repo|repositor", re.I)


_BOARD_HAS_AI_RE = re.compile(r"AI-related roles or teams: [1-9]|Active AI/ML hiring")
_AI_RE = re.compile(r"\b(?:ai|ml|machine learning|llms?)\b", re.I)
_JOBS_RE = re.compile(r"job|role|posting|listing|hiring|position", re.I)
_LIMITED_RE = re.compile(r"\bonly\b|\bjust\b|\bfew\b|limited|minimal|lack|little|zero|\bno\b|\bnone\b", re.I)


def _limited_ai_hiring(text: str) -> bool:
    return bool(_AI_RE.search(text) and _JOBS_RE.search(text) and _LIMITED_RE.search(text))


def drop_limited_ai_hiring_claims(parsed: dict) -> None:
    """Some AI roles out of many is not evidence against an AI claim. Drop
    contradictions, signals and strategy sentences that say it is."""
    before = (len(parsed.get("signals", [])), len(parsed.get("contradictions", [])))
    parsed["contradictions"] = [c for c in parsed.get("contradictions", [])
                                if not _limited_ai_hiring(f"{c.get('claim_b', '')} {c.get('source_b', '')}")]
    parsed["signals"] = [s for s in parsed.get("signals", [])
                         if not _limited_ai_hiring(f"{s.get('signal', '')} {s.get('implication', '')}")]
    strat = parsed.get("sales_strategy") or {}
    for field in ("relevance_reasoning", "recommended_angle", "conversation_starter", "timing_assessment"):
        text = strat.get(field)
        if isinstance(text, str) and _limited_ai_hiring(text):
            kept = [x for x in re.split(r"(?<=[.!?])\s+", text) if not _limited_ai_hiring(x)]
            strat[field] = " ".join(kept) if kept else text
    after = (len(parsed["signals"]), len(parsed["contradictions"]))
    if after != before:
        logger.info(f"AI-hiring gate: board shows AI roles, dropped 'limited AI hiring' claims {before} -> {after}")


def drop_github_claims(parsed: dict) -> None:
    """Remove signals, contradictions and strategy sentences that reason about GitHub."""
    before = (len(parsed.get("signals", [])), len(parsed.get("contradictions", [])))
    parsed["signals"] = [s for s in parsed.get("signals", [])
                         if not _GITHUB_RE.search(f"{s.get('signal', '')} {s.get('source_url', '')}")]
    parsed["contradictions"] = [c for c in parsed.get("contradictions", [])
                                if not _GITHUB_RE.search(f"{c.get('claim_b', '')} {c.get('source_b', '')}")]
    strat = parsed.get("sales_strategy") or {}
    for field in ("relevance_reasoning", "recommended_angle", "conversation_starter", "timing_assessment"):
        text = strat.get(field)
        if isinstance(text, str) and _GITHUB_RE.search(text):
            kept = [x for x in re.split(r"(?<=[.!?])\s+", text) if not _GITHUB_RE.search(x)]
            strat[field] = " ".join(kept) if kept else text
    if "avoid_topics" in strat:
        strat["avoid_topics"] = [t for t in strat["avoid_topics"] if not _GITHUB_RE.search(t)]
    after = (len(parsed["signals"]), len(parsed["contradictions"]))
    if after != before:
        logger.info(f"GitHub gate: no GitHub data, dropped GitHub claims {before} -> {after}")


def _drop_prompt_example_contradictions(parsed: dict) -> None:
    """The prompts teach with example contradictions ("zero AI/ML roles across 25+
    listings", "no customer testimonials, case studies, or press exist"). The model
    sometimes returns one nearly word for word as a finding. A claim_b that is mostly
    a copy of a prompt line is not evidence, so it is dropped."""
    from difflib import SequenceMatcher
    lines = [ln.strip().lower() for ln in
             (SYNTHESIS_SYSTEM_PROMPT + "\n" + CONTRADICTION_RECHECK_PROMPT).splitlines() if len(ln.strip()) > 20]
    kept = []
    for c in parsed.get("contradictions", []):
        claim = (c.get("claim_b") or "").strip().lower().rstrip(".")
        copied = len(claim) >= 20 and any(
            SequenceMatcher(None, claim, ln, autojunk=False).find_longest_match(0, len(claim), 0, len(ln)).size
            >= 0.75 * len(claim)
            for ln in lines
        )
        if copied:
            logger.info(f"FILTERED contradiction copied from a prompt example: {c.get('claim_b', '')[:80]!r}")
            continue
        kept.append(c)
    parsed["contradictions"] = kept


def _filter_enterprise_ats_contradictions(parsed: dict) -> None:
    """
    Deterministic post-synthesis filter for ATS false positives.
    
    Two rules:
    1. ENTERPRISE RULE: If stage is 'Public' or company is clearly large,
       remove any contradiction whose claim_b references job listings,
       job postings, ATS platforms, or job descriptions.
    2. UNAVAILABLE-DATA RULE: If hiring_signals says data is 'unavailable',
       remove any contradiction that draws inferences from job posting data.
       You cannot cite evidence from a dataset that doesn't exist.
    """
    contradictions = parsed.get("contradictions", [])
    if not contradictions:
        return

    stage = parsed.get("stage", "").lower()
    hiring_signals = parsed.get("hiring_signals", [])
    hiring_text = " ".join(str(s) for s in hiring_signals).lower()

    # Detect enterprise context
    is_enterprise = stage in ("public", "fortune 500", "enterprise")
    hiring_unavailable = "unavailable" in hiring_text

    if not is_enterprise and not hiring_unavailable:
        return

    # Keywords that indicate a contradiction is based on ATS/job data
    job_data_keywords = [
        "job listing", "job postings", "job descriptions", "job boards",
        "ats platform", "greenhouse", "lever", "ashby",
        "open positions", "external job", "hiring",
        "zero job", "no job", "zero out of",
        "no ai/ml", "no ai roles", "not mentioned across any job",
    ]

    original_count = len(contradictions)
    filtered = []

    for c in contradictions:
        claim_b = c.get("claim_b", "").lower()
        source_b = c.get("source_b", "").lower()
        resolution = c.get("resolution", "").lower()
        combined = f"{claim_b} {source_b} {resolution}"

        is_job_based = any(kw in combined for kw in job_data_keywords)

        if is_job_based and (is_enterprise or hiring_unavailable):
            logger.info(
                f"FILTERED contradiction (enterprise/unavailable rule): "
                f"'{c.get('claim_a', '')[:60]}' vs '{c.get('claim_b', '')[:60]}'"
            )
            continue

        filtered.append(c)

    parsed["contradictions"] = filtered

    if len(filtered) < original_count:
        removed = original_count - len(filtered)
        logger.info(f"Enterprise ATS filter removed {removed} contradiction(s)")

        # Fix hiring_signals consistency: if we removed job-based contradictions
        # and hiring is unavailable, ensure the message is correct
        if hiring_unavailable and not any("operational constraints" in str(s).lower() for s in hiring_signals):
            pass  # Already says unavailable, which is correct
        elif is_enterprise and not hiring_unavailable:
            # Enterprise but hiring wasn't marked unavailable -- fix it
            parsed["hiring_signals"] = [
                "Hiring data unavailable - company likely uses enterprise ATS platforms"
            ]


def _fix_enterprise_hiring_inference(parsed: dict) -> None:
    """
    Deterministic fix for enterprise hiring inference leaks.

    When a company is Public/Enterprise and ATS data returned nothing,
    this function:
    1. Forces the correct hiring_signals message
    2. Scrubs job-posting references from avoid_topics
    3. Scrubs job-posting references from sales_strategy fields

    This runs AFTER synthesis, so no prompt instruction can override it.
    """
    stage = parsed.get("stage", "").lower()
    is_enterprise = stage in ("public", "fortune 500", "enterprise")

    if not is_enterprise:
        return

    hiring_signals = parsed.get("hiring_signals", [])
    hiring_text = " ".join(str(s) for s in hiring_signals).lower()

    # Detect if the model wrote something other than the standard message
    standard_msg = "hiring data unavailable - company likely uses enterprise ats platforms"
    has_standard = standard_msg in hiring_text

    # Keywords that indicate the model fabricated a hiring inference
    bad_keywords = [
        "no listings", "zero listings", "no job", "zero job",
        "operational constraints", "lack of", "hiring practices",
        "no external job", "not found on", "no postings",
    ]
    has_bad_inference = any(kw in hiring_text for kw in bad_keywords)

    if has_bad_inference or not has_standard:
        # Force the correct message
        parsed["hiring_signals"] = [
            "Hiring data unavailable - company likely uses enterprise ATS platforms"
        ]
        logger.info("Fixed enterprise hiring_signals (was fabricating inference from empty data)")

    # Scrub avoid_topics that reference hiring/job postings
    strategy = parsed.get("sales_strategy", {})
    if isinstance(strategy, dict):
        avoid = strategy.get("avoid_topics", [])
        if isinstance(avoid, list):
            scrubbed_avoid = []
            for topic in avoid:
                topic_lower = str(topic).lower()
                if any(kw in topic_lower for kw in [
                    "hiring", "job posting", "job listing", "ats",
                    "lack of external", "operational constraints",
                    "lack of github", "github presence",
                ]):
                    logger.info(f"Scrubbed avoid_topic: '{topic[:60]}'")
                    continue
                scrubbed_avoid.append(topic)
            strategy["avoid_topics"] = scrubbed_avoid

        # Scrub sales strategy text fields that reference hiring
        for field in ["recommended_angle", "conversation_starter", "timing_assessment",
                       "relevance_reasoning"]:
            value = strategy.get(field, "")
            if isinstance(value, str):
                value_lower = value.lower()
                if any(kw in value_lower for kw in [
                    "lack of ai emphasis in job",
                    "gap between claims and hiring",
                    "job postings suggest",
                    "hiring strategy",
                    "lack of external job postings",
                ]):
                    logger.info(f"Scrubbed job-inference from sales_strategy.{field}")
                    # Replace the problematic sentence rather than wiping the field
                    import re
                    value = re.sub(
                        r'[^.]*(?:job posting|hiring|ats platform|lack of external)[^.]*\.\s*',
                        '', value, flags=re.IGNORECASE
                    )
                    strategy[field] = value.strip() if value.strip() else strategy.get(field, "")

def _strip_orphan_contradiction_refs(parsed: dict) -> None:
    """
    Remove sentences in sales_strategy that mention a contradiction when the
    final contradictions list is empty. Prevents output like "addressing the
    contradiction in their AI claim" alongside `contradictions: []`.
    """
    import re

    if parsed.get("contradictions"):
        return

    strat = parsed.get("sales_strategy") or {}
    pattern = re.compile(r"contradict|inconsisten|discrepanc", re.IGNORECASE)
    for field in ["relevance_reasoning", "recommended_angle", "conversation_starter", "timing_assessment"]:
        text = strat.get(field)
        if not isinstance(text, str) or not pattern.search(text):
            continue
        sentences = re.split(r"(?<=[.!?])\s+", text)
        kept = [s for s in sentences if not pattern.search(s)]
        if kept:
            strat[field] = " ".join(kept)
        else:
            # Whole field was about the phantom contradiction; drop the clause
            strat[field] = pattern.sub("", text).strip() if field == "conversation_starter" else (
                "No evidence-backed angle identified from available sources."
                if field == "recommended_angle" else
                "Fit assessment limited: no contradictions or specific pain points found in available sources."
            )


def _scrub_synthesis_output(parsed: dict) -> None:
    """Post-process synthesis output to remove banned phrases the LLM ignores."""
    import re

    banned_patterns = [
        (r'\bsynergies\b', 'alignment'),
        (r'\bsynergy\b', 'alignment'),
        (r'\bleverage\b', 'use'),
        (r'\bimpressive\b', 'notable'),
        (r'\bremarkable\b', 'notable'),
        (r'\bI noticed\b', 'Your'),
        (r'\bI came across\b', 'Your'),
        (r'\bCongratulations\b', 'Your recent'),
        (r'\bcongratulations\b', 'your recent'),
        (r'\bcongrats\b', 'your recent'),
    ]

    def scrub(text: str) -> str:
        for pattern, replacement in banned_patterns:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        text = re.sub(r'\s*\u2014\s*', ', ', text).replace('\u2013', '-')
        return text

    # Scrub key text fields in sales_strategy
    strat = parsed.get("sales_strategy", {})
    for field in ["conversation_starter", "recommended_angle", "relevance_reasoning", "timing_assessment"]:
        if field in strat and isinstance(strat[field], str):
            strat[field] = scrub(strat[field])


CONTRADICTION_RECHECK_PROMPT = """You are a contradiction detection specialist. Your ONLY job is to find genuine contradictions.

You previously analyzed this company and found NO contradictions. Look again more carefully.

PROCESS:
1. Read the website content. List every positioning claim (e.g., "AI-powered", "developer-first", "open-source", "enterprise-ready", "global platform", "trusted by X customers").
2. For EACH claim, check the careers page, GitHub activity, news, AND external job postings for evidence that SUPPORTS or UNDERMINES it.
3. A contradiction exists ONLY when evidence ACTIVELY UNDERMINES a claim, not just "limited evidence."

CRITICAL ENTERPRISE ATS RULE:
If this company is Public, Fortune 500, or has thousands of employees (Salesforce, Zoom,
Google, Microsoft, etc.): ZERO listings on Greenhouse/Lever/Ashby is EXPECTED because
these companies use Workday, Taleo, or SuccessFactors. Do NOT treat zero ATS listings
as a contradiction for large enterprises. This applies to TIER 2 "zero open positions"
as well. Only flag zero ATS for startups and mid-market companies.

CONTRADICTION QUALITY HIERARCHY:
TIER 1 (STRONG - report these): Specific product/technical claim contradicted by
  specific technical evidence from 2+ sources. Examples:
  - "Claims AI-powered but GitHub shows no ML repos AND external job postings
    (25+ roles analyzed) mention zero AI/ML technologies." 
  - "Claims developer-first but external job board shows 80% sales roles and
    GitHub repos are abandoned."
TIER 2 (MODERATE - report if well-evidenced): Marketing claim contradicted by a
  single strong counter-signal from external job postings OR GitHub. Examples:
  - "Claims AI-first but ZERO out of 30 external job descriptions mention ML, AI,
    data science, PyTorch, or TensorFlow."
  - "Claims developer-first but GitHub repos abandoned for 8+ months."
  - "Claims rapid scaling but external job boards show zero open positions."
    NOTE: This is ONLY valid for startups/mid-market, NOT for Public/enterprise companies.
TIER 3 (WEAK - DO NOT REPORT): "Company's OWN careers page shows few/no open positions."
  A sparse /careers page is NEVER a valid contradiction by itself. Companies hire
  through recruiters, LinkedIn, or external job boards.
  IMPORTANT: This only applies to the company's own careers page, NOT to external
  job board data from Greenhouse, Lever, or Ashby.

EXAMPLES OF GENUINE CONTRADICTIONS:
- Website says "AI-powered" but external job postings show zero AI/ML roles across 25+ listings (Tier 1)
- Claims "developer-first" but external job board department breakdown shows sales outnumber engineering 3:1 (Tier 2)
- Says "trusted by 10,000+ companies" but no customer testimonials, case studies, or press exist (Tier 1)
- Claims "open-source" but all repos are archived or inactive (Tier 2)
- Claims rapid growth but news articles mention layoffs (Tier 1)
- Claims "AI-first" but job descriptions only mention React, Java, SQL with zero ML frameworks (Tier 2)

NOT CONTRADICTIONS (do not report):
- "Claims X but company's own careers page shows no open positions" (Tier 3, never standalone)
- "Enterprise-ready but low GitHub activity" (enterprise code is proprietary)
- "Claims growth but zero ATS listings" for a PUBLIC or large enterprise company (enterprise ATS rule)

If you find a TIER 1 or TIER 2 contradiction, return it as JSON. If nothing genuine exists, return an empty array.
Return ONLY a JSON object with this exact structure:
{"contradictions": [{"claim_a": "what the website claims", "claim_b": "what the evidence shows", "resolution": "why this matters", "sales_implication": "how this changes the sales approach"}]}"""


async def _recheck_contradictions(
    client: AsyncOpenAI,
    domain: str,
    original_user_prompt: str,
    company_name: str,
) -> list[dict] | None:
    """
    Focused second pass that ONLY looks for contradictions.
    Runs when the main synthesis returned 0 contradictions.
    """
    logger.info(f"Running contradiction re-check for {company_name}...")

    try:
        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": CONTRADICTION_RECHECK_PROMPT},
                {"role": "user", "content": original_user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=500,
        )

        usage = response.usage
        if usage:
            cost_tracker.record("gpt-4o", usage.prompt_tokens, usage.completion_tokens, caller="contradiction_recheck")

        result = json.loads(response.choices[0].message.content)
        contradictions = result.get("contradictions", [])

        if contradictions:
            # Ensure re-check contradictions have all required fields
            for c in contradictions:
                c.setdefault("source_a", "website")
                c.setdefault("source_b", "cross-reference")
            logger.info(f"Contradiction re-check found {len(contradictions)} for {company_name}")
            return contradictions
        else:
            logger.info(f"Contradiction re-check confirmed: no genuine contradictions for {company_name}")
            return None

    except Exception as e:
        logger.warning(f"Contradiction re-check failed for {company_name}: {e}")
        return None
