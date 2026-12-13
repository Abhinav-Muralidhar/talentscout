# Talent Market Brief: Software engineer (Austin, US)

Generated: 2026-12-13T19:17:37.119435+00:00

## Executive Summary
Scout analysed 69 relevant Software engineer posting(s) in Austin against 1243 primary Adzuna matches. Across full descriptions, top skills include java, rest, graphql, while verified annual median pay is USD 188,000 (n=5). Market outlook is rated Competitive (Confidence: Medium).

## Recommendations
- **Recommended Title:** Software Engineer (Most common normalized title among relevant postings (tie-broken by target role, then alphabetically).)
- **Salary Band:** USD 150,000 - 200,000 (median USD 188,000, annual) (Confidence: Low)
- **Top 5 Skills:** java, rest, graphql, postgresql, react

## Market Outlook
- **Rating:** Competitive (Confidence: Medium)
- **Scope Note:** Demand-only proxy with no talent supply data.
- **Reason:** Competitive rule fired: total_matches=1243 (>= 300) and distinct_employers=35 (>= 15).

## Demand & Recency
- **Relevant postings analysed:** 69 (Confidence: High)
- **Primary Adzuna total_matches:** 1243
- **Sources:** {'adzuna': 50, 'jsearch': 19}
- **Recency (dated=69, unknown=0):** <=24h: 0, <=7d: 37, <=21d: 63, >21d: 6 (8.7%)

## Top Employers
- Elastic: 12
- Charles Schwab: 5
- DataAnnotation: 4
- Oracle Corporation: 4
- Procore: 4
- IBM: 3
- Apex Systems: 2
- Emerson: 2
- Housecall Pro: 2
- Jobot: 2

## Top Skills (top 10 with >=2 mentions; Full Descriptions Analysed: n=15, Confidence: Medium)
- java: 8/15 (53.3%)
- rest: 6/15 (40.0%)
- graphql: 4/15 (26.7%)
- postgresql: 4/15 (26.7%)
- react: 4/15 (26.7%)
- aws: 3/15 (20.0%)
- c++: 3/15 (20.0%)
- mongodb: 3/15 (20.0%)
- python: 3/15 (20.0%)
- typescript: 3/15 (20.0%)

## Annual Compensation (Verified n=5, Confidence: Low)
- **Disclosure share:** 7.2% (5/69)
- **Methodology:** Calculated from verified, positive, non-predicted annual postings in one currency using each posting's midpoint ((salary_min + salary_max) / 2, or the single provided bound when only min or max is present).
- **Currency / Period:** USD (annual)
- **Median:** USD 188,000.00
- **Middle 50% (P25-P75):** USD 150,000.00 - 200,000.00

## Grounded Insights
- There are 1,243 total job matches for software engineers in Austin, indicating robust demand. (based on 69 postings, confidence: High, metric: `demand.total_matches`)
  - **What this means:** Anchor client volume updates on 69 verified title matches rather than 1243 unscreened search hits.
- The median annual salary is USD 188,000. (based on 5 postings, confidence: Low, metric: `salary.median`)
  - **What this means:** Use USD 150,000-200,000 (median USD 188,000) to calibrate budget expectations with the client (5 disclosed posting(s)).
- Java appears in 53.3% of postings. (based on 15 postings, confidence: Medium, metric: `skills.top_1`)
  - **What this means:** Confirm with the client which of java (8/15 full descriptions) are hard screening cutoffs versus trainable before reviewing profiles.
- Elastic is the leading employer with 12 postings. (based on 69 postings, confidence: High, metric: `employers.top_1`)
  - **What this means:** Review Elastic's 12 posting(s) with the client as a local role benchmark across 35 hiring employer(s).
- 6 postings are older than 21 days, representing 8.7% of the sample. (based on 69 postings, confidence: High, metric: `recency.older_than_stale_days`)
  - **What this means:** Keep client shortlist feedback fast, as 63/69 dated postings appeared within 21 days.

## Run Notes
- **Postings collected / deduped / analysed:** 69 / 69 / 69
- **Full descriptions analysed / snippets excluded:** 15 / 50
- **Truncated descriptions / failed skill batches / missing skill postings:** 4 / 1 / 0
- **Models used:** ['gemini-3.5-flash-lite', 'openai/gpt-oss-120b']
- **Clarification Q&A:**
  - Round 1: Q=['What kind of engineer are you hiring for (software, civil, mechanical, electrical, or data)?', 'Did you mean jobs statewide across Texas, or a specific city in Texas?'] | A=Software engineer, Austin
- **Assumptions:**
  - Country was inferred as US based on the state of Texas.
  - Texas is a state in the United States, inferred country US
  - LLM fallback at assess: used openai/gpt-oss-120b (GoogleAPIError).
  - search: added missing planned source call to match SearchPlan.
  - Inferred salary_period='annual' from Adzuna API convention for postings with numeric salaries.
  - Inferred currency='USD' from country='us' for postings without explicit currency.
  - LLM fallback at filter: used openai/gpt-oss-120b (GoogleAPIError).
  - LLM fallback at extract_skills_batch 2: used openai/gpt-oss-120b (GoogleAPIError).
  - Excluded 50 snippet-only/short posting(s) from skill extraction; used 15 full description(s) as denominator.
  - Truncated 4 job description(s) to 6000 chars for LLM skill extraction.
  - 1 skill extraction batch(es) failed and were excluded from skill counts.
  - LLM fallback at brief: used openai/gpt-oss-120b (GoogleAPIError).
- **Errors:**
  - skill batch 3 failed: AllLLMsFailedError: Primary (gemini-3.5-flash-lite: GoogleAPIError) and fallback (openai/gpt-oss-120b: token-limit error) both failed.
