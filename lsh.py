"""Random-hyperplane LSH for cosine similarity, compared with exact brute force."""
from __future__ import annotations
import numpy as np


def normalize(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n == 0, 1.0, n)


def brute_force(X: np.ndarray, q: np.ndarray, k: int) -> np.ndarray:
    sims = normalize(X) @ (q / (np.linalg.norm(q) or 1.0))
    return np.argsort(-sims, kind="stable")[:k]


class LSHIndex:
    def __init__(self, dim: int, n_tables: int = 8, n_bits: int = 12, seed: int = 0):
        if n_tables < 1 or not 1 <= n_bits <= 62:
            raise ValueError("n_tables >= 1 and 1 <= n_bits <= 62")
        rng = np.random.default_rng(seed)
        self.planes = rng.standard_normal((n_tables, n_bits, dim))
        self.tables: list[dict[int, list[int]]] = [dict() for _ in range(n_tables)]
        self.X = np.empty((0, dim))
        self._pow = 1 << np.arange(n_bits, dtype=np.int64)

    def _codes(self, X: np.ndarray) -> np.ndarray:
        bits = (np.einsum("tbd,nd->tnb", self.planes, X) > 0).astype(np.int64)
        return bits @ self._pow  # (tables, n)

    def add(self, X: np.ndarray) -> None:
        X = normalize(np.asarray(X, dtype=float))
        start = len(self.X)
        self.X = np.vstack([self.X, X])
        codes = self._codes(X)
        for t in range(codes.shape[0]):
            for i, c in enumerate(codes[t]):
                self.tables[t].setdefault(int(c), []).append(start + i)

    def candidates(self, q: np.ndarray) -> set[int]:
        q = normalize(np.asarray(q, dtype=float)[None, :])
        codes = self._codes(q)[:, 0]
        out: set[int] = set()
        for t, c in enumerate(codes):
            out.update(self.tables[t].get(int(c), []))
        return out

    def search(self, q: np.ndarray, k: int = 10) -> tuple[list[int], int]:
        """Returns (ids, number of candidates scored)."""
        cand = sorted(self.candidates(q))
        if not cand:
            return [], 0
        qn = np.asarray(q, dtype=float)
        qn = qn / (np.linalg.norm(qn) or 1.0)
        sims = self.X[cand] @ qn
        order = np.argsort(-sims, kind="stable")[:k]
        return [cand[i] for i in order], len(cand)
