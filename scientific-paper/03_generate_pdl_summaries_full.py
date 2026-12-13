import os, json, re, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from bs4 import BeautifulSoup
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

DATASET_DIR = Path('../dataset')
RESULT_DIR = Path('result/03_generate_pdl_summaries_full')
RESULT_DIR.mkdir(parents=True, exist_ok=True)

GOI_SAMPLE_PATH = DATASET_DIR / 'goi_random_sample_300k_clean.parquet'
PDL_PATH = DATASET_DIR / 'pdl_companies' / 'free_company_dataset.json'

SCRAPE_CHECKPOINT_PATH = RESULT_DIR / 'scrape_checkpoint.csv'
LLM_CHECKPOINT_PATH = RESULT_DIR / 'llm_checkpoint.csv'
FINAL_OUTPUT_PATH = RESULT_DIR / 'pdl_summaries_full.csv'
SUMMARY_STATS_PATH = RESULT_DIR / 'full_run_summary.json'

OLLAMA_BASE_URL = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
OLLAMA_MODEL = 'qwen2.5:14b'

SCRAPE_WORKERS = 32
SCRAPE_CHECKPOINT_EVERY = 2000
LLM_WORKERS = int(os.getenv('OLLAMA_NUM_PARALLEL', '6'))
LLM_CHECKPOINT_EVERY = 500

print(f'[Setup] GOI sample path  : {GOI_SAMPLE_PATH} (exists: {GOI_SAMPLE_PATH.exists()})')
print(f'[Setup] PDL path         : {PDL_PATH} (exists: {PDL_PATH.exists()})')
print(f'[Setup] Ollama           : {OLLAMA_BASE_URL}, model {OLLAMA_MODEL}')
print(f'[Setup] Scrape workers   : {SCRAPE_WORKERS}')
print(f'[Setup] LLM workers      : {LLM_WORKERS} (from OLLAMA_NUM_PARALLEL)')
print(f'[Setup] Scrape checkpoint: {SCRAPE_CHECKPOINT_PATH}')
print(f'[Setup] LLM checkpoint   : {LLM_CHECKPOINT_PATH}')

def normalise_domain(raw):
    if not raw:
        return None
    d = raw.strip().lower()
    d = re.sub(r'^https?://', '', d)
    d = re.sub(r'^www\.', '', d)
    d = d.split('/')[0]
    d = d.strip()
    return d if d else None

goi_df = pd.read_parquet(GOI_SAMPLE_PATH)
goi_df['norm_domain'] = goi_df['domain'].apply(normalise_domain)
goi_domains = set(goi_df['norm_domain'].dropna())
print(f'[GOI] Sample rows: {len(goi_df):,}, unique domains: {len(goi_domains):,}')

overlap_pdl_records = {}
t0 = time.time()
with open(PDL_PATH, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        dom = normalise_domain(rec.get('website'))
        if dom and dom in goi_domains and dom not in overlap_pdl_records:
            overlap_pdl_records[dom] = rec
        if (i + 1) % 10_000_000 == 0:
            print(f'[Stream] {i+1:,} rows processed, {len(overlap_pdl_records):,} matches so far, {time.time()-t0:.0f}s elapsed')

print(f'[Stream] Done. {len(overlap_pdl_records):,} overlap companies with full PDL records, {time.time()-t0:.0f}s elapsed')

goi_lookup = goi_df.set_index('norm_domain')
all_rows = []
for dom, pdl_rec in overlap_pdl_records.items():
    goi_rec = goi_lookup.loc[dom]
    all_rows.append({
        'domain': dom,
        'pdl_name': pdl_rec.get('name'),
        'pdl_industry': pdl_rec.get('industry'),
        'pdl_size': pdl_rec.get('size'),
        'pdl_country': pdl_rec.get('country'),
        'pdl_founded': pdl_rec.get('founded'),
        'goi_summary_real': goi_rec['summary'],
    })

full_df = pd.DataFrame(all_rows)
print(f'[Full set] {len(full_df):,} companies queued for scraping + synthesis')

HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36'}
TIMEOUT_S = 8

def scrape_site(domain):
    for scheme in ('https://', 'http://'):
        try:
            resp = requests.get(f'{scheme}{domain}', headers=HEADERS, timeout=TIMEOUT_S)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, 'html.parser')
            title = soup.title.string.strip() if soup.title and soup.title.string else ''
            meta = soup.find('meta', attrs={'name': 'description'})
            meta_desc = meta['content'].strip() if meta and meta.get('content') else ''
            body_text = ' '.join(soup.get_text(separator=' ', strip=True).split())[:800]
            return {'domain': domain, 'scrape_ok': True, 'title': title, 'meta_description': meta_desc, 'body_excerpt': body_text, 'error': None}
        except Exception as e:
            last_error = str(e)
            continue
    return {'domain': domain, 'scrape_ok': False, 'title': '', 'meta_description': '', 'body_excerpt': '', 'error': last_error}

already_scraped = set()
if SCRAPE_CHECKPOINT_PATH.exists():
    prior = pd.read_csv(SCRAPE_CHECKPOINT_PATH)
    already_scraped = set(prior['domain'])
    print(f'[Scrape] Resuming: {len(already_scraped):,} domains already scraped in a prior run')

to_scrape = [d for d in full_df['domain'] if d not in already_scraped]
print(f'[Scrape] {len(to_scrape):,} domains remaining to scrape (of {len(full_df):,} total)')

def flush_scrape_batch(batch):
    if not batch:
        return
    pd.DataFrame(batch).to_csv(SCRAPE_CHECKPOINT_PATH, mode='a', header=not SCRAPE_CHECKPOINT_PATH.exists(), index=False)

batch = []
n_done = 0
t0 = time.time()
if to_scrape:
    with ThreadPoolExecutor(max_workers=SCRAPE_WORKERS) as ex:
        futures = {ex.submit(scrape_site, d): d for d in to_scrape}
        for fut in as_completed(futures):
            batch.append(fut.result())
            n_done += 1
            if len(batch) >= SCRAPE_CHECKPOINT_EVERY:
                flush_scrape_batch(batch)
                batch = []
            if n_done % 5000 == 0:
                elapsed = time.time() - t0
                rate = n_done / elapsed
                eta_min = (len(to_scrape) - n_done) / rate / 60 if rate > 0 else float('nan')
                print(f'[Scrape] {n_done:,}/{len(to_scrape):,} done, {elapsed:.0f}s elapsed, ~{rate:.1f}/s, ETA {eta_min:.0f} min')
    flush_scrape_batch(batch)
    print(f'[Scrape] Done this run. {time.time()-t0:.0f}s elapsed.')
else:
    print('[Scrape] Nothing left to scrape, all domains already checkpointed.')

scrape_df = pd.read_csv(SCRAPE_CHECKPOINT_PATH)
scrape_df['scrape_ok'] = scrape_df['scrape_ok'].astype(bool)
ok_rate = 100 * scrape_df['scrape_ok'].mean()
print(f'[Scrape] Total checkpointed: {len(scrape_df):,}/{len(full_df):,} ({ok_rate:.1f}% succeeded)')

full_df = full_df.merge(scrape_df, on='domain', how='left')

PROMPT_TEMPLATE = '''You are writing a short company description for a business search index.

Company name: {name}
Industry label: {industry}
Size: {size}
Country: {country}

Website title: {title}
Website meta description: {meta_description}
Website text excerpt: {body_excerpt}

Write a natural-language company description (2-4 sentences) describing what this company actually does, based only on the information above. If the website text looks like a hosting provider, placeholder page, or unrelated content, say so plainly instead of guessing.

Then list 8-10 short keywords describing the company.

Respond with valid JSON only, in this exact shape:
{{"summary": "...", "summary_keywords": ["...", "..."]}}'''

def synthesise_summary(row, retries=2):
    prompt = PROMPT_TEMPLATE.format(
        name=row['pdl_name'] or 'unknown',
        industry=row['pdl_industry'] or 'unknown',
        size=row['pdl_size'] or 'unknown',
        country=row['pdl_country'] or 'unknown',
        title=row['title'] or '(none)',
        meta_description=row['meta_description'] or '(none)',
        body_excerpt=row['body_excerpt'] or '(none)',
    )
    last_error = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                f'{OLLAMA_BASE_URL}/api/generate',
                json={'model': OLLAMA_MODEL, 'prompt': prompt, 'stream': False, 'format': 'json'},
                timeout=90,
            )
            resp.raise_for_status()
            parsed = json.loads(resp.json()['response'])
            return {'domain': row['domain'], 'summary_generated': parsed.get('summary', ''), 'keywords_generated': parsed.get('summary_keywords', []), 'llm_ok': True, 'llm_error': None}
        except Exception as e:
            last_error = str(e)
            time.sleep(2)
    return {'domain': row['domain'], 'summary_generated': '', 'keywords_generated': [], 'llm_ok': False, 'llm_error': last_error}

probe = synthesise_summary(full_df.iloc[0], retries=0)
if not probe['llm_ok']:
    raise RuntimeError(
        f"Ollama call failed on the first test company: {probe['llm_error']}\n"
        f"Check that Ollama is running at {OLLAMA_BASE_URL} and that '{OLLAMA_MODEL}' is pulled, then re-run this cell."
    )
print('[LLM] Probe succeeded, Ollama is reachable and responding.')

already_llm = set()
if LLM_CHECKPOINT_PATH.exists():
    prior = pd.read_csv(LLM_CHECKPOINT_PATH)
    already_llm = set(prior['domain'])
    print(f'[LLM] Resuming: {len(already_llm):,} domains already synthesised in a prior run')

to_process = full_df[~full_df['domain'].isin(already_llm)]
print(f'[LLM] {len(to_process):,} domains remaining (of {len(full_df):,} total)')

def flush_llm_batch(batch):
    if not batch:
        return
    out = pd.DataFrame(batch)
    out['keywords_generated'] = out['keywords_generated'].apply(json.dumps)
    out.to_csv(LLM_CHECKPOINT_PATH, mode='a', header=not LLM_CHECKPOINT_PATH.exists(), index=False)

batch = []
n_done = 0
t0 = time.time()
if len(to_process) > 0:
    with ThreadPoolExecutor(max_workers=LLM_WORKERS) as ex:
        futures = {ex.submit(synthesise_summary, row): row['domain'] for _, row in to_process.iterrows()}
        for fut in as_completed(futures):
            batch.append(fut.result())
            n_done += 1
            if len(batch) >= LLM_CHECKPOINT_EVERY:
                flush_llm_batch(batch)
                batch = []
            if n_done % 1000 == 0:
                elapsed = time.time() - t0
                rate = n_done / elapsed
                eta_hr = (len(to_process) - n_done) / rate / 3600 if rate > 0 else float('nan')
                print(f'[LLM] {n_done:,}/{len(to_process):,} done, {elapsed:.0f}s elapsed, ~{rate:.2f}/s, ETA {eta_hr:.1f} hr')
    flush_llm_batch(batch)
    print(f'[LLM] Done this run. {time.time()-t0:.0f}s elapsed.')
else:
    print('[LLM] Nothing left to process, all domains already checkpointed.')

llm_df = pd.read_csv(LLM_CHECKPOINT_PATH)
llm_df['llm_ok'] = llm_df['llm_ok'].astype(bool)
llm_df['keywords_generated'] = llm_df['keywords_generated'].apply(json.loads)
llm_df['summary_generated'] = llm_df['summary_generated'].fillna('')

print(f'[LLM] Total checkpointed: {len(llm_df):,}/{len(full_df):,}, {100*llm_df["llm_ok"].mean():.1f}% succeeded')

full_df = full_df.merge(llm_df, on='domain', how='left')

from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

scored_mask = full_df['llm_ok'].fillna(False) & full_df['summary_generated'].fillna('').str.len().gt(0)
scored_df = full_df[scored_mask].copy()

print(f'[Score] Encoding {len(scored_df):,} summary pairs...')
emb_generated = model.encode(scored_df['summary_generated'].tolist(), batch_size=256, show_progress_bar=True)
emb_real = model.encode(scored_df['goi_summary_real'].tolist(), batch_size=256, show_progress_bar=True)

cos_sim = np.sum(emb_generated * emb_real, axis=1) / (np.linalg.norm(emb_generated, axis=1) * np.linalg.norm(emb_real, axis=1))
scored_df['similarity_to_real_goi_summary'] = cos_sim

full_df = full_df.merge(scored_df[['domain', 'similarity_to_real_goi_summary']], on='domain', how='left')

print(f'[Score] Scored {len(scored_df):,} of {len(full_df):,} companies')
print(f'[Score] Mean similarity   : {cos_sim.mean():.3f}')
print(f'[Score] Median similarity : {np.median(cos_sim):.3f}')
print(f'[Score] Below 0.3 (likely poor match): {(cos_sim < 0.3).sum():,} ({100*(cos_sim < 0.3).mean():.1f}%)')
print(f'[Score] Above 0.6 (likely good match) : {(cos_sim > 0.6).sum():,} ({100*(cos_sim > 0.6).mean():.1f}%)')

full_df.to_csv(FINAL_OUTPUT_PATH, index=False)

summary_stats = {
    'full_overlap_n': len(full_df),
    'scrape_success_rate_pct': round(100 * full_df['scrape_ok'].fillna(False).mean(), 1),
    'llm_success_rate_pct': round(100 * full_df['llm_ok'].fillna(False).mean(), 1),
    'n_scored': int(len(scored_df)),
    'mean_similarity_to_real_goi_summary': round(float(cos_sim.mean()), 3),
    'median_similarity_to_real_goi_summary': round(float(np.median(cos_sim)), 3),
    'pct_below_0.3_similarity': round(100 * float((cos_sim < 0.3).mean()), 1),
    'pct_above_0.6_similarity': round(100 * float((cos_sim > 0.6).mean()), 1),
    'ollama_model': OLLAMA_MODEL,
    'llm_workers': LLM_WORKERS,
}

with open(SUMMARY_STATS_PATH, 'w', encoding='utf-8') as f:
    json.dump(summary_stats, f, indent=2)

print(f'[Save] Final dataset written to {FINAL_OUTPUT_PATH}')
print(f'[Save] Summary stats written to {SUMMARY_STATS_PATH}')
print(json.dumps(summary_stats, indent=2))
