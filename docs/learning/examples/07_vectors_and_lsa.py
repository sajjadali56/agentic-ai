"""Example 7: cosine similarity by hand, then LSA discovering that car ~ vehicle.

Run:  pipenv run python docs/learning/examples/07_vectors_and_lsa.py
"""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer


def cosine(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


q = np.array([1, 1, 0])
print("cos(q, [1,1,0]) =", round(cosine(q, np.array([1, 1, 0])), 3))   # same direction
print("cos(q, [1,0,1]) =", round(cosine(q, np.array([1, 0, 1])), 3))   # half overlap
print("cos(q, [0,0,1]) =", round(cosine(q, np.array([0, 0, 1])), 3))   # nothing shared

texts = [
    "car vehicle road",
    "car vehicle engine",
    "vehicle road traffic",          # never says "car"
    "banana fruit sweet",
    "apple fruit sweet",
]
counts = CountVectorizer()
X = counts.fit_transform(texts)
svd = TruncatedSVD(n_components=2, random_state=0)
docs = svd.fit_transform(X)
query = svd.transform(counts.transform(["car"]))[0]

print("\nterms:", list(counts.get_feature_names_out()))
for text, vector in zip(texts, docs):
    print(f"cos('car', '{text}') = {cosine(query, vector):+.3f}")
