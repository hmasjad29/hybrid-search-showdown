"""Every number in the report, recomputed from the BM25 and dense run files.
Usage: python paper_numbers.py path/to/token_titans_data_and_runs   ->  results/results.json"""
import json, math, sys, re
from collections import defaultdict, Counter
import numpy as np
from scipy.stats import wilcoxon, mannwhitneyu
import Stemmer, bm25s

ROOT = sys.argv[1] if len(sys.argv) > 1 else "token_titans_data_and_runs"   # folder with datasets/ and runs/
HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))

stem = Stemmer.Stemmer("english"); STOP = set(bm25s.stopwords.STOPWORDS_EN)
def terms(t):
    return set(stem.stemWords([w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP and len(w) > 1]))

def load_run(p):
    r = defaultdict(list)
    for l in open(p):
        q, _, d, k, s, _ = l.split(); r[q].append((int(k), d))
    return {q: [d for _, d in sorted(v)] for q, v in r.items()}

def rrf(a, b, k=60, top=100):
    s = {}
    for run in (a, b):
        for i, d in enumerate(run, 1):
            s[d] = s.get(d, 0) + 1 / (k + i)
    return [d for d, _ in sorted(s.items(), key=lambda x: -x[1])[:top]]

def metrics(r, rel):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(r[:10]) if d in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(10, len(rel))))
    mrr = next((1 / (i + 1) for i, d in enumerate(r[:10]) if d in rel), 0.0)
    return dcg / idcg, len(rel & set(r[:100])) / len(rel), mrr

def boot(diff, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    b = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

OUT = {}
for ds in ["scifact", "fiqa"]:
    corpus = {}
    for l in open(f"{ROOT}/datasets/{ds}/corpus.jsonl"):
        o = json.loads(l); corpus[o["_id"]] = (o.get("title") or "") + " " + (o.get("text") or "")
    queries = {json.loads(l)["_id"]: json.loads(l)["text"] for l in open(f"{ROOT}/datasets/{ds}/queries.jsonl")}
    qrels = defaultdict(set)
    for l in list(open(f"{ROOT}/datasets/{ds}/qrels/test.tsv"))[1:]:
        q, d, s = l.split("\t")
        if int(s) > 0: qrels[q].add(d)
    B, D = load_run(f"{ROOT}/runs/{ds}_bm25_test.trec"), load_run(f"{ROOT}/runs/{ds}_dense_test.trec")
    qs = sorted(qrels)
    runs = {"bm25": {q: B.get(q, []) for q in qs}, "dense": {q: D.get(q, []) for q in qs}}
    runs["hybrid"] = {q: rrf(runs["bm25"][q], runs["dense"][q]) for q in qs}
    per = {m: np.array([metrics(runs[m][q], qrels[q]) for q in qs]) for m in runs}
    R = {"n_docs": len(corpus), "n_test_queries": len(qs), "rel_per_query": float(np.mean([len(qrels[q]) for q in qs])),
         "mean_query_words": float(np.mean([len(queries[q].split()) for q in qs])),
         "mean_doc_words": float(np.mean([len(t.split()) for t in corpus.values()])),
         "empty_bm25_lists": sum(1 for q in qs if not runs["bm25"][q])}
    R["scores"] = {m: {"ndcg10": float(per[m][:, 0].mean()), "recall100": float(per[m][:, 1].mean()),
                       "mrr10": float(per[m][:, 2].mean())} for m in runs}
    nd = {m: per[m][:, 0] for m in runs}
    R["tests"] = {}
    for a, b in [("hybrid", "bm25"), ("hybrid", "dense"), ("dense", "bm25")]:
        diff = nd[a] - nd[b]
        R["tests"][f"{a}_vs_{b}"] = {"gain": float(diff.mean()), "p": float(wilcoxon(nd[a], nd[b]).pvalue),
                                     "ci95": boot(diff), "better": int((diff > 0).sum()),
                                     "worse": int((diff < 0).sum()), "same": int((diff == 0).sum())}
    stack = np.vstack([nd["bm25"], nd["dense"], nd["hybrid"]])
    best = stack == stack.max(axis=0); sole = best.sum(axis=0) == 1
    R["sole_best"] = {m: int((best[i] & sole).sum()) for i, m in enumerate(["bm25", "dense", "hybrid"])}
    R["sole_best"]["tie"] = int((~sole).sum())
    R["k_sweep"] = {k: float(np.mean([metrics(rrf(runs["bm25"][q], runs["dense"][q], k=k), qrels[q])[0] for q in qs]))
                    for k in [1, 10, 30, 60, 100, 200]}
    # rank traces of the disagreements
    mech = Counter()
    for i, q in enumerate(qs):
        h, b = nd["hybrid"][i], nd["bm25"][i]
        if h == b: continue
        rk = lambda m, d: runs[m][q].index(d) + 1 if d in runs[m][q] else None
        tr = {d: (rk("bm25", d), rk("dense", d), rk("hybrid", d)) for d in qrels[q]}
        if h > b:
            top = {d: v for d, v in tr.items() if v[2] and v[2] <= 10}
            if any(v[0] is None for v in top.values()): mech["win_rescue"] += 1
            elif any(v[1] and v[0] and v[2] < v[0] and v[2] <= min(v[0], v[1]) for v in top.values()): mech["win_agreement"] += 1
            else: mech["win_promotion"] += 1
        else:
            lost = [v for v in tr.values() if v[0] and v[0] <= 10 and (v[2] is None or v[2] > v[0])]
            mech["loss_dense_missing" if any(v[1] is None for v in lost) else "loss_dense_low"] += 1
    R["rank_trace"] = dict(mech)
    # word overlap
    ov = np.array([max(len(terms(queries[q]) & terms(corpus[d])) / max(1, len(terms(queries[q]))) for d in qrels[q]) for q in qs])
    bins = {"low": ov < 0.34, "medium": (ov >= 0.34) & (ov < 0.67), "high": ov >= 0.67}
    R["overlap_bins"] = {k: {"n": int(m.sum()), "bm25": float(nd["bm25"][m].mean()), "dense": float(nd["dense"][m].mean()),
                             "hybrid": float(nd["hybrid"][m].mean()), "gain": float((nd["hybrid"] - nd["bm25"])[m].mean())}
                         for k, m in bins.items()}
    w, l = ov[nd["hybrid"] > nd["bm25"]], ov[nd["hybrid"] < nd["bm25"]]
    R["overlap_wins_vs_losses"] = {"median_wins": float(np.median(w)), "median_losses": float(np.median(l)),
                                   "p": float(mannwhitneyu(w, l).pvalue)}
    OUT[ds] = R

# error-analysis patterns (grouped from the written reasons) and annotator split
import csv
pat = list(csv.DictReader(open(f"{HERE}/results/error_patterns.csv")))
OUT["patterns"] = {f"{k[0]}: {k[1]}": n for k, n in sorted(Counter((r["dataset"], r["pattern"]) for r in pat).items())}
rows = list(csv.DictReader(open(f"{HERE}/results/error_analysis.csv")))
OUT["annotators"] = dict(Counter(r["annotator"] for r in rows))
OUT["analyzed"] = dict(Counter((r["dataset"] + "_" + r["winner"]) for r in rows))
# risk check, from the Colab notebook output (training split needs the dense model)
OUT["risk_check"] = {"split": "scifact train", "queries": 809, "helped": 59, "share": 59 / 809,
                     "bm25_ndcg10": 0.696, "dense_ndcg10": 0.660}
json.dump(OUT, open(f"{HERE}/results/results.json", "w"), indent=1)

for ds in ["scifact", "fiqa"]:
    R = OUT[ds]
    print(f"\n== {ds}: {R['n_docs']} docs, {R['n_test_queries']} q, {R['rel_per_query']:.2f} rel/q, "
          f"q words {R['mean_query_words']:.1f}, doc words {R['mean_doc_words']:.0f}, empty bm25 {R['empty_bm25_lists']}")
    for m, v in R["scores"].items(): print(f"  {m:6s} " + "  ".join(f"{k} {x:.3f}" for k, x in v.items()))
    for k, v in R["tests"].items(): print(f"  {k}: gain {v['gain']:+.4f} p {v['p']:.2g} CI [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] b/w/s {v['better']}/{v['worse']}/{v['same']}")
    print("  sole best", R["sole_best"], "\n  k", {k: round(v, 3) for k, v in R["k_sweep"].items()})
    print("  trace", R["rank_trace"])
    for k, v in R["overlap_bins"].items(): print(f"  overlap {k}: n {v['n']} bm25 {v['bm25']:.3f} dense {v['dense']:.3f} hyb {v['hybrid']:.3f} gain {v['gain']:+.3f}")
    print("  overlap wins vs losses", R["overlap_wins_vs_losses"])
print("\npatterns", OUT["patterns"]); print("annotators", OUT["annotators"]); print("analyzed", OUT["analyzed"])
