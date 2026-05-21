from __future__ import annotations

import pickle
from pathlib import Path
from dataclasses import dataclass

from music21 import corpus, chord, note

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
CACHE_DIR.mkdir(exist_ok=True)


@dataclass(frozen=True)
class ComposerSpec:
    key: str
    label: str
    style: str
    search_term: str
    max_pieces: int
    gm_preset: int = 0  # GM Acoustic Grand Piano por defecto


COMPOSERS: dict[str, ComposerSpec] = {
    "bach": ComposerSpec("bach", "J.S. Bach", "Barroco (corales)", "bach", 40),
    "mozart": ComposerSpec("mozart", "W.A. Mozart", "Clásico (sonatas)", "mozart", 11),
    "beethoven": ComposerSpec("beethoven", "L.v. Beethoven", "Clásico tardío", "beethoven", 15),
    "folk": ComposerSpec("folk", "Folk Irlandés", "Ryan's Mammoth", "ryansMammoth", 60),
}


def _extract_notes(score) -> list[str]:
    notes: list[str] = []
    for element in score.flatten().notes:
        if isinstance(element, chord.Chord):
            top = max(element.pitches, key=lambda p: p.ps)
            notes.append(top.nameWithOctave)
        elif isinstance(element, note.Note):
            notes.append(element.pitch.nameWithOctave)
    return notes


def load_composer(spec: ComposerSpec, progress=None) -> list[list[str]]:
    cache_file = CACHE_DIR / f"{spec.key}.pkl"
    if cache_file.exists():
        with cache_file.open("rb") as f:
            return pickle.load(f)

    results = list(corpus.search(spec.search_term))[: spec.max_pieces]
    sequences: list[list[str]] = []
    for idx, item in enumerate(results):
        if progress is not None:
            progress(spec.key, idx + 1, len(results))
        try:
            score = corpus.parse(item.sourcePath)
            seq = _extract_notes(score)
            if len(seq) >= 8:
                sequences.append(seq)
        except Exception:
            continue

    with cache_file.open("wb") as f:
        pickle.dump(sequences, f)
    return sequences
