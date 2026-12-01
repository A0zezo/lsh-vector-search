# lsh-vector-search

Random-hyperplane LSH (locality-sensitive hashing) for approximate nearest-neighbor search under cosine similarity, benchmarked against exact brute force in numpy.

## What it does

- `LSHIndex` hashes vectors with random hyperplanes into `n_tables` hash tables of `n_bits` bits each.
- Query: collect the union of buckets across tables (candidates), then score only those candidates exactly.
- `brute_force` scores every vector, as the ground truth.

## Real output (python demo.py, seed fixed, 20000 x 64 corpus, 100 queries, k=10)

```
corpus 20000 x 64, 100 queries, k=10
tables bits  recall@10  avg cand % scanned  ms/query
     4   14      0.213        52      0.3%      8.55
     8   12      0.483       175      0.9%      9.46
    16   10      0.870       684      3.4%      9.38
    24    8      0.987      2404     12.0%     10.74
brute force: 8.63 ms/query (includes re-normalising the corpus each call)
```

## Honest limits

- The tables/bits knob trades recall against candidate count exactly as theory predicts (24 tables / 8 bits reaches 0.987 recall while scoring 12% of the corpus).
- At 20k vectors there is no wall-clock win: numpy brute force is already ~9 ms/query, and collecting candidate sets in Python costs about the same. LSH pays off at much larger corpora or memory-constrained settings; this repo demonstrates the recall/scanned-fraction tradeoff, not a speed record.
- Data is synthetic Gaussian clusters, fixed seed, single run on one machine.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 8 tests
```
