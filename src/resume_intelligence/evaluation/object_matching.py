"""Similarity and optimal matching used by evaluation only.

Two jobs:

* `similarity()` — a deterministic 0..1 score between two short strings, combining
  edit similarity with token containment (so "Monica Herrera" matches
  "Herrera, Monica" and "SQL Server" matches "SQL Server 2019");
* `best_assignment()` — Hungarian assignment on a similarity matrix, so a greedy
  pairing can never steal the best match from a later record.

This module is imported by `ie_metrics`/`evaluator`; nothing in the inference
path imports it.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

_PUNCT = re.compile(r"[^\w\s+#.]", re.UNICODE)
_SPACES = re.compile(r"\s+")
_DOTS = re.compile(r"\.(?!\w)")


def normalize_text(text: object) -> str:
    """Lowercase, accent-free, punctuation-light form used for comparison."""
    if text is None:
        return ""
    value = unicodedata.normalize("NFKD", str(text))
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.casefold()
    value = _PUNCT.sub(" ", value)
    value = _DOTS.sub(" ", value)
    return _SPACES.sub(" ", value).strip()


def similarity(left: object, right: object, *, allow_containment: bool = True) -> float:
    """0..1 similarity of two values (1.0 for equal normalised strings).

    Token containment ("Herrera, Monica" vs "Monica Herrera") is on by default;
    `allow_containment=False` gives the plain edit ratio, which `strict` scoring
    uses when a short value must not match a long value that merely contains it.
    """
    a, b = normalize_text(left), normalize_text(right)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    score = SequenceMatcher(None, a, b).ratio()
    if allow_containment:
        tokens_a, tokens_b = set(a.split()), set(b.split())
        if tokens_a and tokens_b:
            containment = len(tokens_a & tokens_b) / min(len(tokens_a), len(tokens_b))
            score = max(score, containment)
    return score


def hungarian(cost: list[list[float]]) -> list[int]:
    """Minimum-cost assignment for an n x m matrix (n <= m).

    Returns, for every row, the assigned column index. Classic O(n^2 m)
    shortest-augmenting-path implementation, no external dependency.
    """
    if not cost or not cost[0]:
        return []
    rows, columns = len(cost), len(cost[0])
    if rows > columns:  # transposed assignment is not supported by this variant
        raise ValueError("hungarian() needs rows <= columns")

    infinity = float("inf")
    u = [0.0] * (rows + 1)
    v = [0.0] * (columns + 1)
    p = [0] * (columns + 1)
    way = [0] * (columns + 1)

    for row in range(1, rows + 1):
        p[0] = row
        column0 = 0
        minv = [infinity] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = infinity
            column1 = -1
            for column in range(1, columns + 1):
                if used[column]:
                    continue
                current = cost[row0 - 1][column - 1] - u[row0] - v[column]
                if current < minv[column]:
                    minv[column] = current
                    way[column] = column0
                if minv[column] < delta:
                    delta = minv[column]
                    column1 = column
            for column in range(columns + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minv[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while column0:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1

    assignment: list[int] = [-1] * rows
    for column in range(1, columns + 1):
        if p[column]:
            assignment[p[column] - 1] = column - 1
    return assignment


def best_assignment(scores: list[list[float]], threshold: float) -> list[tuple[int, int, float]]:
    """Pair rows and columns maximising total similarity, dropping weak pairs.

    `scores[i][j]` is the similarity of prediction i and ground truth j. Pairs
    below `threshold` are removed after the optimal assignment, so neither a
    crowded nor a sparse list can force a bad match.
    """
    if not scores or not scores[0]:
        return []
    rows, columns = len(scores), len(scores[0])
    if rows == 0 or columns == 0:
        return []
    transposed = rows > columns
    matrix = scores
    if transposed:
        matrix = [[scores[i][j] for i in range(rows)] for j in range(columns)]
    padded_rows, padded_columns = len(matrix), len(matrix[0])
    size = max(padded_rows, padded_columns)
    cost = [[1.0] * size for _ in range(size)]
    for row in range(padded_rows):
        for column in range(padded_columns):
            cost[row][column] = 1.0 - matrix[row][column]
    assignment = hungarian(cost)

    pairs: list[tuple[int, int, float]] = []
    for row, column in enumerate(assignment):
        if column < 0 or row >= padded_rows or column >= padded_columns:
            continue
        score = matrix[row][column]
        if score < threshold:
            continue
        original_row, original_column = (column, row) if transposed else (row, column)
        pairs.append((original_row, original_column, score))
    return pairs


__all__ = ["best_assignment", "hungarian", "normalize_text", "similarity"]
