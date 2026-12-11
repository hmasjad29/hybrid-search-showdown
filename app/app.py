"""
Hybrid Search Showdown - demo app (Token Titans, CSCI 4845/5845)

Run:   pip install -r requirements.txt
       streamlit run app.py

Needs the project data folder (datasets/ and runs/). By default the app looks next to this file,
then in ./token_titans_data_and_runs. Set DATA_DIR to point somewhere else.
"""
import os, json, math, re
from collections import defaultdict

import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
RRF_K, TOP_K = 60, 100
DATASETS = {"SciFact": "scifact", "FiQA": "fiqa"}


def find_data_dir():
    for d in [os.environ.get("DATA_DIR", ""), HERE, os.path.join(HERE, "token_titans_data_and_runs")]:
        if d and os.path.isdir(os.path.join(d, "datasets")) and os.path.isdir(os.path.join(d, "runs")):
            return d
    return None


DATA_DIR = find_data_dir()

# ---------------------------------------------------------------- data

@st.cache_resource(show_spinner="Loading dataset ...")
def load_dataset(name):
    base = os.path.join(DATA_DIR, "datasets", name)
    corpus = {}
    with open(os.path.join(base, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[str(d["_id"])] = (d.get("title") or "", d.get("text") or "")
    queries = {}
    with open(os.path.join(base, "queries.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            queries[str(d["_id"])] = d["text"]
    qrels = defaultdict(set)
    df = pd.read_csv(os.path.join(base, "qrels", "test.tsv"), sep="\t", dtype=str)
    for q, d, s in zip(df.iloc[:, 0], df.iloc[:, 1], df.iloc[:, 2]):
        if int(float(s)) > 0:
            qrels[q].add(d)
    runs = {}
    for method, tag in [("BM25", "bm25"), ("Dense", "dense")]:
        r = defaultdict(list)
        with open(os.path.join(DATA_DIR, "runs", f"{name}_{tag}_test.trec")) as f:
            for line in f:
                q, _, d, rank, _, _ = line.split()
                r[q].append((int(rank), d))
        runs[method] = {q: [d for _, d in sorted(v)] for q, v in r.items()}
    return {"corpus": corpus, "queries": queries, "qrels": dict(qrels), "runs": runs}


def rrf(list_a, list_b, k=RRF_K, top_k=TOP_K):
    score = {}
    for lst in (list_a, list_b):
        for rank, d in enumerate(lst, start=1):
            score[d] = score.get(d, 0.0) + 1.0 / (k + rank)
    return [d for d, _ in sorted(score.items(), key=lambda x: -x[1])[:top_k]]


def ndcg10(ranked, rel):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:10]) if d in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(10, len(rel))))
    return dcg / idcg if idcg else 0.0


@st.cache_data(show_spinner="Scoring all test queries ...")
def score_table(name):
    data = load_dataset(name)
    rows = []
    for q, rel in data["qrels"].items():
        b, d = data["runs"]["BM25"].get(q, []), data["runs"]["Dense"].get(q, [])
        rows.append({"query_id": q, "BM25": ndcg10(b, rel), "Dense": ndcg10(d, rel), "Hybrid": ndcg10(rrf(b, d), rel)})
    return pd.DataFrame(rows).set_index("query_id")


@st.cache_data
def load_labels():
    path = os.path.join(HERE, "error_analysis.csv")
    if not os.path.exists(path):
        path = os.path.join(DATA_DIR, "error_analysis.csv")
    return pd.read_csv(path, dtype={"query_id": str}) if os.path.exists(path) else None

# ---------------------------------------------------------------- live search (typed queries)

@st.cache_resource(show_spinner="Building the BM25 index ...")
def bm25_index(name):
    import bm25s, Stemmer
    data = load_dataset(name)
    ids = list(data["corpus"])
    stemmer = Stemmer.Stemmer("english")
    tokens = bm25s.tokenize([(t + " " + x).strip() for t, x in data["corpus"].values()],
                            stopwords="en", stemmer=stemmer, show_progress=False)
    model = bm25s.BM25(k1=1.2, b=0.75)
    model.index(tokens, show_progress=False)
    return model, ids, stemmer


def bm25_search(name, text):
    import bm25s
    model, ids, stemmer = bm25_index(name)
    tok = bm25s.tokenize([text], stopwords="en", stemmer=stemmer, show_progress=False)
    res, scores = model.retrieve(tok, k=TOP_K, show_progress=False)
    return [ids[i] for i, s in zip(res[0], scores[0]) if s > 0]


@st.cache_resource(show_spinner="Loading the dense model ...")
def dense_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embedding_path(name):
    return os.path.join(DATA_DIR, "datasets", f"{name}_app_embeddings.npz")


@st.cache_resource(show_spinner=False)
def doc_embeddings(name):
    path = embedding_path(name)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return list(z["ids"]), z["emb"]
    data = load_dataset(name)
    ids = list(data["corpus"])
    emb = dense_model().encode([(t + " " + x).strip() for t, x in data["corpus"].values()], batch_size=64,
                               normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    np.savez(path, ids=np.array(ids, dtype=object), emb=emb.astype(np.float32))
    return ids, emb


def dense_search(name, text):
    ids, emb = doc_embeddings(name)
    q = dense_model().encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    top = np.argsort(-(emb @ q))[:TOP_K]
    return [ids[i] for i in top]

# ---------------------------------------------------------------- display helpers

def doc_preview(data, doc_id, n=220):
    title, text = data["corpus"].get(doc_id, ("", ""))
    body = text[:n] + ("..." if len(text) > n else "")
    return title, body


def show_list(data, ranked, rel, n=10):
    for rank, d in enumerate(ranked[:n], start=1):
        title, body = doc_preview(data, d)
        mark = " **[relevant]**" if d in rel else ""
        st.markdown(f"**{rank}.** {title or '(no title)'}{mark}  \n<small>doc {d} · {body}</small>",
                    unsafe_allow_html=True)


def rank_of(lst, d):
    return lst.index(d) + 1 if d in lst else "not in top 100"

# ---------------------------------------------------------------- pages

st.set_page_config(page_title="Hybrid Search Showdown", layout="wide")

if DATA_DIR is None:
    st.error("Data folder not found. Put app.py inside token_titans_data_and_runs/ "
             "(next to datasets/ and runs/), or set the DATA_DIR environment variable.")
    st.stop()

st.sidebar.title("Hybrid Search Showdown")
st.sidebar.caption("Token Titans · CSCI 4845/5845 · Fall 2026")
page = st.sidebar.radio("Page", ["Compare search methods", "Results", "Error analysis"])
ds_label = st.sidebar.selectbox("Dataset", list(DATASETS))
ds = DATASETS[ds_label]
data = load_dataset(ds)

if page == "Compare search methods":
    st.header("Compare BM25, dense and hybrid search")
    mode = st.radio("Query", ["Pick a test query", "Type your own"], horizontal=True)

    rel, scores = set(), None
    if mode == "Pick a test query":
        table = score_table(ds)
        show = st.selectbox("Show", ["all test queries", "hybrid better than BM25", "BM25 better than hybrid"])
        ids = list(table.index)
        if show == "hybrid better than BM25":
            ids = list(table.index[table["Hybrid"] > table["BM25"]])
        elif show == "BM25 better than hybrid":
            ids = list(table.index[table["Hybrid"] < table["BM25"]])
        start = {"scifact": "1279", "fiqa": "6907"}.get(ds)   # good demo examples: hybrid fixes BM25
        qid = st.selectbox(f"Test query ({len(ids)})", ids, index=ids.index(start) if start in ids else 0,
                           format_func=lambda q: f"{q}: {data['queries'][q]}")
        text = data["queries"][qid]
        rel = data["qrels"][qid]
        lists = {"BM25": data["runs"]["BM25"].get(qid, []), "Dense": data["runs"]["Dense"].get(qid, [])}
        scores = table.loc[qid]
    else:
        text = st.text_input("Your query", "Does vitamin D affect birth weight?" if ds == "scifact"
                             else "Should I pay off my mortgage early or invest?")
        if not text.strip():
            st.stop()
        lists = {"BM25": bm25_search(ds, text)}
        have_cache = os.path.exists(embedding_path(ds))
        if not have_cache:
            minutes = "1-2" if ds == "scifact" else "10-20"
            st.info(f"Dense search needs document embeddings for {ds_label}. Computing them takes about "
                    f"{minutes} minutes on a laptop CPU, once; they are saved for next time.")
        if have_cache or st.button(f"Compute {ds_label} embeddings"):
            try:
                with st.spinner("Embedding documents (one time) ..."):
                    lists["Dense"] = dense_search(ds, text)
            except Exception as e:
                st.warning(f"Dense search unavailable here ({e}). Showing BM25 only.")
        if "Dense" not in lists:
            lists["Dense"] = []

    lists["Hybrid (RRF)"] = rrf(lists["BM25"], lists["Dense"])
    st.markdown(f"**Query:** {text}")
    if rel:
        st.caption(f"{len(rel)} relevant document(s) in the test labels. Ranks: " + "; ".join(
            f"doc {d}: BM25 {rank_of(lists['BM25'], d)}, dense {rank_of(lists['Dense'], d)}, "
            f"hybrid {rank_of(lists['Hybrid (RRF)'], d)}" for d in rel))

    cols = st.columns(3)
    for col, (m, ranked) in zip(cols, lists.items()):
        with col:
            st.subheader(m)
            if scores is not None:
                key = "Hybrid" if m.startswith("Hybrid") else m
                st.metric("nDCG@10", f"{scores[key]:.3f}")
            if not ranked:
                st.write("No results.")
            show_list(data, ranked, rel)

    if mode == "Pick a test query":
        labels = load_labels()
        if labels is not None:
            row = labels[(labels["dataset"] == ds_label) & (labels["query_id"] == qid)]
            if len(row):
                r = row.iloc[0]
                st.markdown(f"**Why ({r['winner']} won):** {r['why_it_happened']}  \n<small>Annotated by {r['annotator']}</small>",
                            unsafe_allow_html=True)

elif page == "Results":
    st.header("Results on the test sets")
    rows = []
    for label, name in DATASETS.items():
        t = score_table(name)
        rows.append({"dataset": label, "queries": len(t), "BM25": t["BM25"].mean(), "Dense": t["Dense"].mean(),
                     "Hybrid (RRF)": t["Hybrid"].mean(), "Hybrid - BM25": (t["Hybrid"] - t["BM25"]).mean(),
                     "hybrid better": int((t["Hybrid"] > t["BM25"]).sum()),
                     "same": int((t["Hybrid"] == t["BM25"]).sum()),
                     "BM25 better": int((t["Hybrid"] < t["BM25"]).sum())})
    st.dataframe(pd.DataFrame(rows).set_index("dataset").round(3), width="stretch")
    st.markdown("nDCG@10 averaged over all test queries. Wilcoxon signed-rank test, hybrid vs BM25: "
                "SciFact p = 0.00082, FiQA p = 1.6e-36 (both below 0.025). Hybrid vs dense on FiQA: p = 0.94.")
    t = score_table(ds)
    st.subheader(f"{ds_label}: hybrid minus BM25, per query")
    st.bar_chart((t["Hybrid"] - t["BM25"]).sort_values().reset_index(drop=True), height=260)

else:
    st.header("Error analysis")
    labels = load_labels()
    if labels is None:
        st.warning("error_analysis.csv not found next to app.py.")
        st.stop()
    sub = labels[labels["dataset"] == ds_label]
    st.markdown("Every query where BM25 and hybrid disagree on SciFact (95), and a random sample of 60 on FiQA "
                "(30 hybrid wins, 30 BM25 wins). For each one we wrote down why the winner won.")
    st.dataframe(pd.crosstab(sub["annotator"], sub["winner"], margins=True), width="stretch")
    c1, c2 = st.columns(2)
    winner = c1.selectbox("Winner", ["all", "Hybrid", "BM25"])
    who = c2.selectbox("Annotator", ["all"] + sorted(sub["annotator"].unique()))
    if winner != "all":
        sub = sub[sub["winner"] == winner]
    if who != "all":
        sub = sub[sub["annotator"] == who]
    st.dataframe(sub[["query_id", "query", "bm25_ndcg10", "hybrid_ndcg10", "winner", "annotator", "why_it_happened"]],
                 width="stretch", hide_index=True)
    if len(sub):
        qid = st.selectbox("Look at one query", list(sub["query_id"]),
                           format_func=lambda q: f"{q}: {data['queries'][q]}")
        rel = data["qrels"][qid]
        b, d = data["runs"]["BM25"].get(qid, []), data["runs"]["Dense"].get(qid, [])
        h = rrf(b, d)
        st.markdown(f"**Why:** {sub[sub['query_id'] == qid].iloc[0]['why_it_happened']}")
        for doc in rel:
            title, body = doc_preview(data, doc, 400)
            st.markdown(f"**Relevant:** {title}  \n{body}  \nRanks: BM25 {rank_of(b, doc)}, dense {rank_of(d, doc)}, "
                        f"hybrid {rank_of(h, doc)}")
        cols = st.columns(2)
        for col, (m, lst) in zip(cols, [("BM25 #1", b), ("Dense #1", d)]):
            if lst:
                title, body = doc_preview(data, lst[0], 300)
                col.markdown(f"**{m}{' (relevant)' if lst[0] in rel else ''}:** {title}  \n<small>{body}</small>",
                             unsafe_allow_html=True)
