# Hybrid Search Showdown (Token Titans, CSCI 4845/5845, Fall 2026)

Does Reciprocal Rank Fusion of BM25 and a dense retriever (all-MiniLM-L6-v2) beat BM25 on
BEIR SciFact and FiQA-2018, and why? Final report submitted on Canvas (CSCI 4845/5845).

| nDCG@10 (test) | BM25 | Dense | Hybrid (RRF, k=60) |
|---|---|---|---|
| SciFact (300 queries) | 0.679 | 0.645 | **0.715** |
| FiQA-2018 (648 queries) | 0.253 | **0.369** | 0.366 |

## Contents
- `Hybrid_Search_Final.ipynb`: full pipeline (data download, BM25, dense, RRF, metrics, Wilcoxon tests,
  win counts, risk check, word overlap, bootstrap CIs, RRF-k sweep, error-analysis sheet, figures).
  Run in Colab with a T4 GPU: Runtime > Run all (about 7 minutes). Upload `results/error_analysis.csv` first.
- `datasets.zip`: SciFact and FiQA-2018 (BEIR format); unzip in place.
- `runs/`: the BM25 and dense top-100 runs on both test sets (TREC format) used in the report.
- `paper_numbers.py`: recomputes every number in the report from `runs/` and the BEIR files:
  `python paper_numbers.py .` after unzipping `datasets.zip`. Writes `results/results.json`.
- `results/error_analysis.csv`: the 155 analyzed disagreement queries (all 95 SciFact, 60 sampled FiQA,
  seed 42) with scores, annotator and the reason the winner won.
- `results/error_patterns.csv`: the recurring pattern assigned to each analyzed query (Table 5 of the report).
- `rrf.py`, `evaluate_all.py`: standalone fusion and evaluation scripts over the run files.
- `app/`: Streamlit demo comparing the three methods per query (`streamlit run app/app.py`, see app/README.txt).

## Settings
bm25s (Lucene variant) k1=1.2, b=0.75, English stop words, Snowball stemmer, title + text.
sentence-transformers/all-MiniLM-L6-v2, normalized embeddings, exact cosine search, batch 128.
RRF k=60 (not tuned), fused list cut to 100. Wilcoxon signed-rank, two-sided, p < 0.025;
paired bootstrap 10,000 resamples, seed 0. FiQA error-analysis sample: random seed 42.

## Data
`datasets.zip` holds the BEIR versions of SciFact and FiQA-2018 (Thakur et al., 2021) used in the report.
Unzip it next to `runs/` to get `datasets/scifact/` and `datasets/fiqa/` (corpus.jsonl, queries.jsonl, qrels/).
Then `python paper_numbers.py .` regenerates every number, and the demo app runs with `streamlit run app/app.py`
(set `DATA_DIR=.` if needed). The notebook can also download the same files itself.
