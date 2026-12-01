import time
import numpy as np
from lsh import LSHIndex, brute_force

rng = np.random.default_rng(0)
N, D, K, Q = 20000, 64, 10, 100
centers = rng.standard_normal((50, D))
X = centers[rng.integers(0, 50, N)] + 0.6 * rng.standard_normal((N, D))
queries = centers[rng.integers(0, 50, Q)] + 0.6 * rng.standard_normal((Q, D))
print(f"corpus {N} x {D}, {Q} queries, k={K}")
print(f"{'tables':>6}{'bits':>5}{'recall@10':>11}{'avg cand':>10}{'% scanned':>10}{'ms/query':>10}")
for tables, bits in [(4, 14), (8, 12), (16, 10), (24, 8)]:
    idx = LSHIndex(D, tables, bits, seed=1)
    idx.add(X)
    rec, cands = [], []
    t0 = time.perf_counter()
    for q in queries:
        ids, n = idx.search(q, K)
        truth = set(brute_force(X, q, K).tolist())
        rec.append(len(truth & set(ids)) / K)
        cands.append(n)
    ms = (time.perf_counter() - t0) / Q * 1000
    print(f"{tables:>6}{bits:>5}{np.mean(rec):>11.3f}{np.mean(cands):>10.0f}{np.mean(cands)/N*100:>9.1f}%{ms:>10.2f}")
t0 = time.perf_counter()
for q in queries:
    brute_force(X, q, K)
print(f"brute force: {(time.perf_counter()-t0)/Q*1000:.2f} ms/query (includes re-normalising the corpus each call)")
