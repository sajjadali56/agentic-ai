"""Example 8: how to *measure* a retriever: precision@k, recall@k, MRR, nDCG.

Run:  pipenv run python docs/learning/examples/08_retrieval_metrics.py
"""

import math

relevant = {"A", "C"}                 # ground truth for one query (labelled by a human)
system_1 = ["A", "B", "C", "D", "E"]  # ranked results from two retrievers
system_2 = ["B", "A", "D", "C", "E"]


def precision_at(k, ranked):
    return sum(d in relevant for d in ranked[:k]) / k


def recall_at(k, ranked):
    return sum(d in relevant for d in ranked[:k]) / len(relevant)


def reciprocal_rank(ranked):
    return next((1 / i for i, d in enumerate(ranked, 1) if d in relevant), 0.0)


def ndcg_at(k, ranked):
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal


for name, ranked in [("system 1", system_1), ("system 2", system_2)]:
    print(
        f"{name}: P@3={precision_at(3, ranked):.3f}  R@3={recall_at(3, ranked):.3f}  "
        f"RR={reciprocal_rank(ranked):.3f}  nDCG@5={ndcg_at(5, ranked):.3f}"
    )
