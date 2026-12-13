#!/usr/bin/env python
# coding: utf-8

# # 06 - Judge Pooled PDL Candidates with a Local LLM (qwen2.5:14b)
# 
# Adapts the judging harness from the thesis's notebook 66 (`66_production_independent_judging.ipynb`), but with one judge instead of two: the local Ollama `qwen2.5:14b` model already validated in Phase 2/3 of the research log, instead of the paid Claude + Gemini pair. Since there is only one judge here, there is no unanimous-agreement/manual-tie-break split, every judged candidate becomes a silver label directly. The reliability check for this single judge is deferred to notebook 08, where Marmee blind-labels a sample and a Cohen's kappa is computed between her labels and this judge's, the same role notebook 72 played for the thesis's LLM-LLM agreement.
# 
# The rating rubric is carried over unchanged from notebook 66 (0 = not relevant, 1 = partially relevant, 2 = highly relevant), only the candidate's field names are remapped from GOI's schema (`nace_code`, `organization_type`, `district`, `municipality`) to PDL's (`industry`, `size`, `country`), per the field mapping documented in the research log's Phase 1.
# 
# **Must be run on the cluster with Ollama already serving** on `OLLAMA_BASE_URL` (same setup as `run3.sh`/`run4.sh`), not on the login node.

# In[ ]:


import os
import json
import time
import requests
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("result/06_pdl_judging")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = OUTPUT_DIR / "judge_cache.json"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11435")
OLLAMA_MODEL = "qwen2.5:14b"

# Set to a small number (e.g. 3) to sanity-check the judge on a handful of queries before trusting it with
# all 907 candidates, same precedent as the thesis's own notebook 66 PILOT_N_QUERIES and this project's own
# Phase 2 pilot before Phase 3's full run. Pilot (3 queries, 118 candidates) reviewed and validated under the
# corrected prompt, so this is now None for the full 907-candidate run.
PILOT_N_QUERIES = None

pooled_df = pd.read_json("result/05_pdl_pooling/pooled_candidates.json")
print(f"[Load] {len(pooled_df):,} pooled candidates available across {pooled_df['query_id'].nunique()} queries")

if PILOT_N_QUERIES is not None:
    pilot_query_ids = sorted(pooled_df["query_id"].unique())[:PILOT_N_QUERIES]
    judge_df = pooled_df[pooled_df["query_id"].isin(pilot_query_ids)].reset_index(drop=True)
    print(f"PILOT MODE: judging {len(judge_df)} candidates across {PILOT_N_QUERIES} queries")
else:
    judge_df = pooled_df
    print(f"FULL RUN: judging all {len(judge_df)} candidates across {judge_df['query_id'].nunique()} queries")


# In[ ]:


JUDGE_PROMPT_TEMPLATE = """You are judging search result relevance for a company search engine.

Search query: "{query}"

Candidate company:
Name: {name}
Country: {country}
Size: {size}
Industry: {industry}
Summary: {summary}
Summary keywords: {summary_keywords}

Rate how relevant this company is to the search query, using exactly one of these labels:
2 = highly relevant: a strong, direct match, the kind of company someone searching this query would expect and want to find. This means the company IS the thing the query describes, not a company that serves, sells to, bills, insures, reviews/aggregates, or owns/manages companies that are the thing the query describes.
1 = partially relevant: related to the query but not a strong direct match. This includes companies whose core business is serving, selling to, billing, insuring, reviewing/aggregating, or owning/managing companies in the query's target industry, without being in that industry themselves (for example, a medical billing company serving healthcare providers is not itself a healthcare provider; a software review or comparison site is not itself a software company; a venture capital firm that owns and actively manages software companies is not itself a software company). It also includes companies that fit the query's intent for only one line of business among several unrelated ones, or that are a near-miss on geography or vertical (e.g. the right industry in the wrong country for a country-specific query, or a company in an adjacent industry that does some of the query's activity as a secondary line of business).
0 = not relevant: nothing meaningful to do with the query. This includes a company whose only connection to the query's industry is a minor, incidental mention, not core to what the company actually does (for example, a transportation company's discount program for healthcare workers does not make it partially relevant to "healthcare providers", that connection is too tangential to count as 1), and a company that merely mentions a query-related term in passing without it describing what the company actually does.

If the summary gives no verifiable content to judge from (placeholder text, clearly broken description), use 0 rather than guessing based on the name alone. Judge based on what the company currently does, not speculation about unstated subsidiaries or past business lines.

Respond with ONLY a JSON object: {{"label": <0, 1, or 2>, "reason": "<one short sentence>"}}"""


def build_prompt(row):
    kws = row["summary_keywords"] if isinstance(row["summary_keywords"], list) else []
    return JUDGE_PROMPT_TEMPLATE.format(
        query=row["query"], name=row["name"] or "unknown", country=row["country"] or "unknown",
        size=row["size"] or "unknown", industry=row["industry"] or "unknown",
        summary=row["summary"] or "unknown", summary_keywords=", ".join(kws) or "unknown",
    )


def parse_judge_reply(text):
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        parsed = json.loads(text[start:end])
        return int(parsed["label"]), parsed.get("reason", "")
    except (ValueError, KeyError, json.JSONDecodeError):
        return None, f"UNPARSEABLE: {text[:200]}"


def judge_ollama(prompt, max_retries=4):
    url = f"{OLLAMA_BASE_URL}/api/generate"
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}, timeout=120)
            resp.raise_for_status()
            return parse_judge_reply(resp.json()["response"])
        except (requests.exceptions.RequestException, KeyError) as e:
            if attempt == max_retries - 1:
                return None, f"ERROR: {e}"
            time.sleep(5 * (2 ** attempt))


# In[ ]:


cache = json.load(open(CACHE_PATH)) if CACHE_PATH.exists() else {}
print(f"[Resume] {len(cache)} cached entries loaded")

# Checkpointing every 50 candidates (not every single one) once the pool reached ~38K candidates (POOL_K=1000):
# writing the whole growing cache dict to disk after every candidate was fine at 907 candidates, but becomes
# real, avoidable I/O overhead over tens of thousands, and losing at most 50 candidates of work on interruption
# is a reasonable tradeoff for a multi-hour job, not a resumability regression.
CHECKPOINT_EVERY = 50
since_last_checkpoint = 0

for i, row in judge_df.iterrows():
    key = f'{row["query_id"]}::{row["domain"]}'
    if cache.get(key, {}).get("label") is not None:
        continue  # already judged, skip -- resumable like the thesis's checkpointed runs

    label, reason = judge_ollama(build_prompt(row))
    cache[key] = {"label": label, "reason": reason}
    since_last_checkpoint += 1

    if since_last_checkpoint >= CHECKPOINT_EVERY or (i + 1) == len(judge_df):
        tmp_path = CACHE_PATH.with_suffix(".json.tmp")
        json.dump(cache, open(tmp_path, "w"), indent=2, default=str)
        tmp_path.replace(CACHE_PATH)  # atomic save
        since_last_checkpoint = 0

    if (i + 1) % 500 == 0 or (i + 1) == len(judge_df):
        n_done = sum(1 for e in cache.values() if e.get("label") is not None)
        print(f"  row {i+1}/{len(judge_df)}, {n_done} judged so far", flush=True)

print("[Done] Judging complete.")


# In[ ]:


silver_rows = []
for i, row in judge_df.iterrows():
    key = f'{row["query_id"]}::{row["domain"]}'
    entry = cache.get(key, {})
    if entry.get("label") is None:
        continue  # call failed or was unparseable -- excluded rather than guessed
    silver_rows.append({
        "query_id": row["query_id"], "query": row["query"], "domain": row["domain"], "name": row["name"],
        "summary": row["summary"], "sources": row["sources"], "silver_label": entry["label"], "reason": entry["reason"],
    })

if not silver_rows:
    sample_reasons = {k: v["reason"] for k, v in list(cache.items())[:3]}
    raise RuntimeError(
        f"0/{len(judge_df)} candidates got a usable label -- every judge call failed or was unparseable. "
        f"This is almost always OLLAMA_BASE_URL not actually reaching a running Ollama server (check the "
        f"cache's error reasons below before assuming the judge prompt itself is the problem):\n{sample_reasons}"
    )

silver_df = pd.DataFrame(silver_rows)
silver_df.to_json(OUTPUT_DIR / "silver_labels.json", orient="records", indent=2)
print(f"[Save] {len(silver_df):,}/{len(judge_df):,} candidates got a usable silver label")
print(silver_df["silver_label"].value_counts().sort_index())

