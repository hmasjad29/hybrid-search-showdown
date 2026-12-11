"""
Token Titans - Reciprocal Rank Fusion (k = 60) for ALL test queries.
Usage:  python rrf.py            (run from inside token_titans_data_and_runs/)
Writes: runs/<dataset>_hybrid_test.trec   (top 100 per query, same TREC format)

Changes from the first version:
  - each run file is read ONCE (the old loader re-read the whole file per query)
  - fuses every test query, not only query "1"
  - tie-break matches the README / check-in notebook: equal RRF score ->
    better (smaller) original rank first, and on the same rank the BM25 doc first
  - fused list is cut to 100 so Recall@100 is fair against BM25 and dense
  - scores written as 1000 - rank, so pytrec_eval / ranx keep our exact order
"""
from collections import defaultdict


def load_trec_run(filepath):
    """Return {query_id: [doc_id, doc_id, ...]} in rank order."""
    run = defaultdict(list)
    with open(filepath) as file:
        for line in file:
            qid, _, doc_id, rank, _score, _name = line.split()
            run[qid].append((int(rank), doc_id))
    return {qid: [d for _, d in sorted(pairs)] for qid, pairs in run.items()}


def reciprocal_rank_fusion(bm25_results, dense_results, k=60, depth=100):
    rrf_scores = defaultdict(float)
    first_seen = {}  # (rank, list) where the doc first appears; list 0 = BM25, 1 = dense

    for rank, doc_id in enumerate(bm25_results, start=1):
        rrf_scores[doc_id] += 1 / (k + rank)
        first_seen.setdefault(doc_id, (rank, 0))

    for rank, doc_id in enumerate(dense_results, start=1):
        rrf_scores[doc_id] += 1 / (k + rank)
        first_seen.setdefault(doc_id, (rank, 1))

    ranked = sorted(rrf_scores, key=lambda d: (-rrf_scores[d], first_seen[d]))
    return [(d, rrf_scores[d]) for d in ranked[:depth]]


def test_query_ids(qrels_path):
    with open(qrels_path) as f:
        next(f)  # skip header
        return sorted({line.split("\t")[0] for line in f})


if __name__ == "__main__":
    for dataset in ["scifact", "fiqa"]:
        bm25 = load_trec_run(f"runs/{dataset}_bm25_test.trec")
        dense = load_trec_run(f"runs/{dataset}_dense_test.trec")
        qids = test_query_ids(f"datasets/{dataset}/qrels/test.tsv")

        out_path = f"runs/{dataset}_hybrid_test.trec"
        with open(out_path, "w") as out:
            for qid in qids:
                fused = reciprocal_rank_fusion(bm25.get(qid, []), dense.get(qid, []))
                for rank, (doc_id, _rrf) in enumerate(fused, start=1):
                    out.write(f"{qid} Q0 {doc_id} {rank} {1000 - rank} {dataset}_hybrid\n")
        print(f"{dataset}: fused {len(qids)} queries -> {out_path}")

    # quick look, same as the original script
    bm25 = load_trec_run("runs/scifact_bm25_test.trec")
    dense = load_trec_run("runs/scifact_dense_test.trec")
    print("\nSciFact query 1 - top 10 hybrid")
    print("Rank\tDocument ID\tRRF Score")
    for rank, (doc_id, score) in enumerate(reciprocal_rank_fusion(bm25["1"], dense["1"])[:10], start=1):
        print(f"{rank}\t{doc_id}\t{score:.5f}")
