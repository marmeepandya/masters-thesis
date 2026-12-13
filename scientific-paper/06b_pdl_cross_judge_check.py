import os
import json
import time
import requests
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("result/06b_pdl_cross_judge_check")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = OUTPUT_DIR / "judge_cache_llama.json"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11435")
OLLAMA_MODEL = "llama3.1:8b"  # different family from qwen2.5:14b, which both generated and judges in notebook 06

pooled_df = pd.read_json("result/05_pdl_pooling/pooled_candidates.json")

# Same 3-query pilot scope as notebook 06's pilot, so the comparison is apples-to-apples against its 118 labels
PILOT_QUERY_N = 3
pilot_query_ids = sorted(pooled_df["query_id"].unique())[:PILOT_QUERY_N]
judge_df = pooled_df[pooled_df["query_id"].isin(pilot_query_ids)].reset_index(drop=True)
print(f"[Load] {len(judge_df)} candidates across {PILOT_QUERY_N} queries, same scope as notebook 06's pilot")

# Identical rubric to notebook 06's corrected prompt -- only the judge model differs in this notebook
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

cache = json.load(open(CACHE_PATH)) if CACHE_PATH.exists() else {}
print(f"[Resume] {len(cache)} cached entries loaded")

for i, row in judge_df.iterrows():
    key = f'{row["query_id"]}::{row["domain"]}'
    if cache.get(key, {}).get("label") is not None:
        continue

    label, reason = judge_ollama(build_prompt(row))
    cache[key] = {"label": label, "reason": reason}

    tmp_path = CACHE_PATH.with_suffix(".json.tmp")
    json.dump(cache, open(tmp_path, "w"), indent=2, default=str)
    tmp_path.replace(CACHE_PATH)

    if (i + 1) % 25 == 0 or (i + 1) == len(judge_df):
        n_done = sum(1 for e in cache.values() if e.get("label") is not None)
        print(f"  row {i+1}/{len(judge_df)}, {n_done} judged so far", flush=True)

print("[Done] llama3.1:8b judging complete.")

llama_rows = []
for i, row in judge_df.iterrows():
    key = f'{row["query_id"]}::{row["domain"]}'
    entry = cache.get(key, {})
    if entry.get("label") is None:
        continue
    llama_rows.append({
        "query_id": row["query_id"], "domain": row["domain"], "name": row["name"],
        "llama_label": entry["label"], "llama_reason": entry["reason"],
    })

if not llama_rows:
    sample_reasons = {k: v["reason"] for k, v in list(cache.items())[:3]}
    raise RuntimeError(f"0/{len(judge_df)} candidates got a usable label. Sample errors: {sample_reasons}")

llama_df = pd.DataFrame(llama_rows)
llama_df.to_json(OUTPUT_DIR / "llama_labels.json", orient="records", indent=2)
print(f"[Save] {len(llama_df)}/{len(judge_df)} candidates got a usable llama3.1:8b label")
print(llama_df["llama_label"].value_counts().sort_index())

from sklearn.metrics import cohen_kappa_score, confusion_matrix

qwen_cache = json.load(open("result/06_pdl_judging/judge_cache.json"))
qwen_rows = []
for i, row in judge_df.iterrows():
    key = f'{row["query_id"]}::{row["domain"]}'
    entry = qwen_cache.get(key, {})
    if entry.get("label") is not None:
        qwen_rows.append({"query_id": row["query_id"], "domain": row["domain"], "qwen_label": entry["label"]})
qwen_df = pd.DataFrame(qwen_rows)

merged = llama_df.merge(qwen_df, on=["query_id", "domain"], how="inner")
print(f"[Merge] {len(merged)} candidates with both a qwen2.5:14b and a llama3.1:8b label")

kappa_3class = cohen_kappa_score(merged["qwen_label"], merged["llama_label"])
print(f"3-class cross-judge Cohen's kappa (qwen2.5:14b vs. llama3.1:8b): {kappa_3class:.3f}")

merged["qwen_binary"] = (merged["qwen_label"] >= 2).astype(int)
merged["llama_binary"] = (merged["llama_label"] >= 2).astype(int)
kappa_binary = cohen_kappa_score(merged["qwen_binary"], merged["llama_binary"])
print(f"Binary cross-judge Cohen's kappa (relevant >=2 vs. not): {kappa_binary:.3f}")

print("\nConfusion matrix (rows=qwen, cols=llama):")
print(confusion_matrix(merged["qwen_label"], merged["llama_label"], labels=[0, 1, 2]))

disagreements = merged[merged["qwen_label"] != merged["llama_label"]]
print(f"\n[Disagreement] {len(disagreements)}/{len(merged)} candidates where the two judges disagree")
print(disagreements[["name", "qwen_label", "llama_label"]].to_string(index=False))
