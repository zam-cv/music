from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MarkovModel:
    order: int
    states: list[str]                # vocabulario de notas
    state_to_idx: dict[str, int]
    matrix: np.ndarray               # orden 1: (N, N); orden 2: (N*N, N)
    start_probs: np.ndarray          # distribución de inicio sobre estados (N,)
    bigram_starts: list[tuple[int, int]] | None = None  # bigramas observados para semilla orden 2

    def row_for(self, history: list[str]) -> np.ndarray:
        if self.order == 1:
            i = self.state_to_idx[history[-1]]
            return self.matrix[i]
        i = self.state_to_idx[history[-2]]
        j = self.state_to_idx[history[-1]]
        return self.matrix[i * len(self.states) + j]


def build_model(sequences: list[list[str]], order: int = 1, alpha: float = 0.01) -> MarkovModel:
    vocab = sorted({n for seq in sequences for n in seq})
    state_to_idx = {n: i for i, n in enumerate(vocab)}
    n = len(vocab)

    if order == 1:
        counts = np.full((n, n), alpha, dtype=np.float64)
        for seq in sequences:
            for a, b in zip(seq, seq[1:]):
                counts[state_to_idx[a], state_to_idx[b]] += 1
        matrix = counts / counts.sum(axis=1, keepdims=True)
    elif order == 2:
        counts = np.full((n * n, n), alpha, dtype=np.float64)
        for seq in sequences:
            for a, b, c in zip(seq, seq[1:], seq[2:]):
                row = state_to_idx[a] * n + state_to_idx[b]
                counts[row, state_to_idx[c]] += 1
        matrix = counts / counts.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"Orden no soportado: {order}")

    start_counts = np.ones(n, dtype=np.float64)
    for seq in sequences:
        if seq:
            start_counts[state_to_idx[seq[0]]] += 1
    start_probs = start_counts / start_counts.sum()

    bigram_starts: list[tuple[int, int]] | None = None
    if order == 2:
        bigram_starts = []
        for seq in sequences:
            for a, b in zip(seq, seq[1:]):
                bigram_starts.append((state_to_idx[a], state_to_idx[b]))

    return MarkovModel(
        order=order,
        states=vocab,
        state_to_idx=state_to_idx,
        matrix=matrix,
        start_probs=start_probs,
        bigram_starts=bigram_starts,
    )


def generate(model: MarkovModel, n_notes: int, rng: np.random.Generator | None = None) -> list[str]:
    rng = rng or np.random.default_rng()
    states = model.states
    out: list[str] = []

    if model.order == 2 and model.bigram_starts:
        a, b = model.bigram_starts[rng.integers(len(model.bigram_starts))]
        out.append(states[a])
        out.append(states[b])
    else:
        out.append(states[rng.choice(len(states), p=model.start_probs)])

    while len(out) < n_notes:
        probs = model.row_for(out)
        out.append(states[rng.choice(len(states), p=probs)])
    return out[:n_notes]


def top_transitions(model: MarkovModel, k: int = 8) -> list[tuple[str, str, float]]:
    if model.order != 1:
        return []
    triples: list[tuple[str, str, float]] = []
    for i, src in enumerate(model.states):
        for j, dst in enumerate(model.states):
            triples.append((src, dst, float(model.matrix[i, j])))
    triples.sort(key=lambda t: t[2], reverse=True)
    return triples[:k]


def note_histogram(sequences: list[list[str]]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for seq in sequences:
        for n in seq:
            hist[n] = hist.get(n, 0) + 1
    return hist
