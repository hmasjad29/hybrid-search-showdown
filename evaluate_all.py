"""
Token Titans - full evaluation: BM25 vs Dense vs Hybrid (RRF, k=60)
Usage:  python evaluate_all.py <path to token_titans_data_and_runs>

What it does, for each dataset (SciFact, FiQA):
  1. loads the test qrels and the BM25 / dense run files (top-100 each)
  2. fuses them with Reciprocal Rank Fusion (k=60), tie-break: BM25 doc first
  3. computes nDCG@10 and Recall@100 per query (own code, cross-checked with pytrec_eval)
  4. Wilcoxon signed-rank test (two-sided) on per-query nDCG@10, hybrid vs BM25
  5. counts per-query wins/losses/ties and lists the 20 biggest-difference queries
"""
import sys, os, json, math
from collections import defaultdict
from scipy.stats import wilcoxon

K_RRF = 60


def load_qrels(path):
    qrels = defaultdict(dict)
    with open(path) as f:
        next(f)  # header
        for line in f:
            qid, did, s = line.strip().split("\t")
            if int(s) > 0:
                qrels[qid][did] = int(s)
    return qrels


def load_run(path):
    """Read a TREC file ONCE into {qid: [doc ids in rank order]}."""
    run = defaultdict(list)
    with open(path) as f:
        for line in f:
            qid, _, did, rank, score, _ = line.split()
            run[qid].append((int(rank), did))
    return {q: [d for _, d in sorted(v)] for q, v in run.items()}


def rrf(bm25_list, dense_list, k=K_RRF, depth=100):
    scores = defaultdict(float)
    first_seen = {}  # tie-break: order of first appearance, BM25 list first
    for r, d in enumerate(bm25_list, 1):
        scores[d] += 1 / (k + r)
        first_seen.setdefault(d, (0, r))
    for r, d in enumerate(dense_list, 1):
        scores[d] += 1 / (k + r)
        first_seen.setdefault(d, (1, r))
    # equal score -> smaller rank first; same rank -> BM25 doc first
    order = sorted(scores, key=lambda d: (-scores[d], first_seen[d][1], first_seen[d][0]))
    return order[:depth]


def ndcg_at_k(ranked, rel, k=10):
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked, rel, k=100):
    return len(set(ranked[:k]) & set(rel)) / len(rel) if rel else 0.0


def to_pytrec(run):
    # strictly decreasing scores so pytrec_eval keeps OUR order (README warning)
    return {q: {d: float(1000 - i) for i, d in enumerate(docs)} for q, docs in run.items()}


def main(root):
    import pytrec_eval
    report = {}
    for ds in ["scifact", "fiqa"]:
        qrels = load_qrels(f"{root}/datasets/{ds}/qrels/test.tsv")
        bm25 = load_run(f"{root}/runs/{ds}_bm25_test.trec")
        dense = load_run(f"{root}/runs/{ds}_dense_test.trec")
        qids = sorted(qrels)
        runs = {
            "bm25": {q: bm25.get(q, []) for q in qids},
            "dense": {q: dense.get(q, []) for q in qids},
        }
        runs["hybrid"] = {q: rrf(runs["bm25"][q], runs["dense"][q]) for q in qids}

        per_q = {m: {q: ndcg_at_k(runs[m][q], qrels[q]) for q in qids} for m in runs}
        rec = {m: {q: recall_at_k(runs[m][q], qrels[q]) for q in qids} for m in runs}

        ev = pytrec_eval.RelevanceEvaluator(dict(qrels), {"ndcg_cut.10", "recall.100"})
        print(f"\n===== {ds.upper()}  ({len(qids)} test queries) =====")
        print(f"{'method':8s} {'nDCG@10':>8s} {'R@100':>7s}   pytrec_eval check")
        res = {}
        for m in runs:
            pt = ev.evaluate({q: v for q, v in to_pytrec(runs[m]).items() if v})
            pt_ndcg = sum(pt.get(q, {}).get("ndcg_cut_10", 0) for q in qids) / len(qids)
            pt_rec = sum(pt.get(q, {}).get("recall_100", 0) for q in qids) / len(qids)
            n = sum(per_q[m].values()) / len(qids)
            r = sum(rec[m].values()) / len(qids)
            res[m] = {"ndcg10": n, "recall100": r}
            print(f"{m:8s} {n:8.4f} {r:7.4f}   ({pt_ndcg:.4f}, {pt_rec:.4f})")

        # significance: hybrid vs BM25 (and vs dense for context)
        for other in ["bm25", "dense"]:
            a = [per_q["hybrid"][q] for q in qids]
            b = [per_q[other][q] for q in qids]
            p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox").pvalue
            diff = res["hybrid"]["ndcg10"] - res[other]["ndcg10"]
            res[f"hyb_minus_{other}"] = diff
            res[f"p_vs_{other}"] = p
            print(f"hybrid - {other}: {diff:+.4f} nDCG@10, Wilcoxon p = {p:.2e}"
                  f"  -> {'significant' if p < 0.025 else 'NOT significant'} at 0.025")

        # per-query wins
        w = sum(per_q["hybrid"][q] > per_q["bm25"][q] + 1e-12 for q in qids)
        l = sum(per_q["hybrid"][q] < per_q["bm25"][q] - 1e-12 for q in qids)
        t = len(qids) - w - l
        res["wins_losses_ties_vs_bm25"] = (w, l, t)
        print(f"per-query vs BM25: hybrid wins {w}, loses {l}, ties {t}")

        # complementarity: queries where dense finds a relevant doc in top-10 that BM25 misses in top-100
        comp = sum(any(d in qrels[q] and d not in set(runs["bm25"][q]) for d in runs["dense"][q][:10]) for q in qids)
        res["dense_rescues_pct"] = comp / len(qids)
        print(f"dense top-10 has a relevant doc absent from BM25 top-100: {comp}/{len(qids)} = {comp/len(qids):.1%}")
        empty = [q for q in qids if not runs["bm25"][q]]
        print(f"queries with EMPTY BM25 list: {len(empty)} {empty[:5]}")

        # 20 largest |hybrid - bm25| for error analysis
        qtext = {}
        with open(f"{root}/datasets/{ds}/queries.jsonl") as f:
            for line in f:
                o = json.loads(line); qtext[o["_id"]] = o["text"]
        top20 = sorted(qids, key=lambda q: -abs(per_q["hybrid"][q] - per_q["bm25"][q]))[:20]
        res["top20"] = [(q, round(per_q["bm25"][q], 3), round(per_q["hybrid"][q], 3), qtext[q]) for q in top20]
        report[ds] = res
    return report


if __name__ == "__main__":
    rep = main(sys.argv[1])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    json.dump(rep, open(out, "w"), indent=1)
