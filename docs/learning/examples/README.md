# Handbook examples

Small, runnable scripts used by `docs/learning/handbook.tex`. Each one teaches one idea.
No LLM or API key is needed.

```sh
pipenv run python docs/learning/examples/01_state_nodes_edges.py
```

| File | Concept |
| --- | --- |
| 01_state_nodes_edges.py | State, nodes, fixed edges, `invoke` vs `stream` |
| 02_reducers.py | Overwrite vs `Annotated[list, operator.add]` |
| 03_retry_loop.py | Conditional edges, loops, failure recovery, execution limits |
| 04_human_approval.py | Checkpointer, `thread_id`, `interrupt`, `Command(resume=)`, `get_state` |
| 05_agent_loop_without_llm.py | The agent loop (think → act → observe) with real tools |
| 06_bm25_by_hand.py | BM25 computed by hand and checked against `BM25Index` |
| 07_vectors_and_lsa.py | Cosine similarity; LSA finding car ≈ vehicle |
| 08_retrieval_metrics.py | Precision@k, recall@k, MRR, nDCG |
| 09_hybrid_rrf.py | Hybrid search with Reciprocal Rank Fusion |
| 10_sqlite_vector_store.py | A vector store in SQLite: persist, sync, metadata filters |

`output/` holds each script's printed output; the handbook includes those files.
Regenerate them after changing an example:

```sh
for f in docs/learning/examples/[01]*.py; do n=$(basename "$f" .py); pipenv run python "$f" 2>/dev/null | grep -v "^Loading .env" > "docs/learning/examples/output/$n.txt"; done
```
