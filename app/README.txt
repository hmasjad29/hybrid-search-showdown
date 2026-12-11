Hybrid Search Showdown - demo app
=================================

1. Copy app.py, requirements.txt, error_analysis.csv and the .streamlit folder
   INTO the token_titans_data_and_runs folder (next to datasets/ and runs/).
2. In a terminal, inside that folder:
       pip install -r requirements.txt
       streamlit run app.py
3. The app opens in the browser at http://localhost:8501

Pages
- Compare search methods: pick any test query (filter: hybrid better / BM25 better) and see the
  top 10 of BM25, dense and hybrid side by side, relevant documents marked, nDCG@10 for each,
  and the reason from the error analysis for that query. You can also type your own query.
- Results: the main table for both datasets.
- Error analysis: the 155 analyzed queries with the reason for each; filter by winner or annotator.

Typed queries: BM25 works right away. Dense search needs document embeddings, computed once
(SciFact about 1-2 minutes on a laptop CPU, FiQA 10-20 minutes) and saved for next time.
For the live demo, compute the SciFact embeddings BEFORE the presentation.
