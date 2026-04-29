"""Core logic for the Linxicon-style word similarity app.

Uses the `sentence-transformers/all-MiniLM-L6-v2` model (the same encoder used
by Linxicon) to embed a vocabulary of common English words, then finds words
whose cosine similarity to a query word is at or above a threshold.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import requests

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DATA_DIR = Path(__file__).resolve().parent / "data"
WORDS_FILE = DATA_DIR / "words.txt"
INDEX_FILE = DATA_DIR / "embeddings.npz"

# Norvig's word frequency list derived from a Google n-gram corpus. It's a
# stable, plain-text source we can pull a top-N vocabulary from.
WORD_LIST_URL = "https://norvig.com/ngrams/count_1w.txt"
DEFAULT_VOCAB_SIZE = 20_000

_WORD_RE = re.compile(r"^[a-z]+$")


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_word_list(
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    min_length: int = 2,
    max_length: int = 20,
) -> list[str]:
    """Download a frequency-ranked word list and return the top `vocab_size`
    alphabetic words. Caches the result to ``data/words.txt``.
    """
    ensure_data_dir()
    if WORDS_FILE.exists():
        words = [w.strip() for w in WORDS_FILE.read_text(encoding="utf-8").splitlines()]
        words = [w for w in words if w]
        if len(words) >= vocab_size:
            return words[:vocab_size]

    response = requests.get(WORD_LIST_URL, timeout=60)
    response.raise_for_status()

    words: list[str] = []
    seen: set[str] = set()
    for line in response.text.splitlines():
        parts = line.split()
        if not parts:
            continue
        word = parts[0].lower()
        if not _WORD_RE.match(word):
            continue
        if not (min_length <= len(word) <= max_length):
            continue
        if word in seen:
            continue
        seen.add(word)
        words.append(word)
        if len(words) >= vocab_size:
            break

    WORDS_FILE.write_text("\n".join(words), encoding="utf-8")
    return words


def load_words() -> list[str]:
    if not WORDS_FILE.exists():
        raise FileNotFoundError(
            f"{WORDS_FILE} not found. Build the index first (run build_index.py "
            "or launch the Streamlit app)."
        )
    return [w for w in WORDS_FILE.read_text(encoding="utf-8").splitlines() if w]


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def build_index(
    words: Iterable[str] | None = None,
    batch_size: int = 64,
    progress_callback=None,
) -> tuple[list[str], np.ndarray]:
    """Embed the vocabulary with all-MiniLM-L6-v2 and cache to disk.

    Returns the list of words and an L2-normalised embedding matrix.
    `progress_callback(done, total)` is invoked after each batch if provided.
    """
    from sentence_transformers import SentenceTransformer

    word_list = list(words) if words is not None else download_word_list()

    model = SentenceTransformer(MODEL_NAME)

    chunks: list[np.ndarray] = []
    total = len(word_list)
    for start in range(0, total, batch_size):
        batch = word_list[start : start + batch_size]
        emb = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        chunks.append(emb.astype(np.float32))
        if progress_callback is not None:
            progress_callback(min(start + batch_size, total), total)

    embeddings = np.vstack(chunks)
    embeddings = _l2_normalize(embeddings)

    ensure_data_dir()
    np.savez_compressed(
        INDEX_FILE,
        words=np.array(word_list, dtype=object),
        embeddings=embeddings,
    )
    return word_list, embeddings


def load_index() -> tuple[list[str], np.ndarray]:
    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            f"{INDEX_FILE} not found. Build it first (run build_index.py or "
            "launch the Streamlit app, which will build it on first run)."
        )
    data = np.load(INDEX_FILE, allow_pickle=True)
    words = list(data["words"])
    embeddings = data["embeddings"].astype(np.float32)
    return words, embeddings


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string and return an L2-normalised vector."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    vec = model.encode([query], convert_to_numpy=True).astype(np.float32)
    return _l2_normalize(vec)[0]


def embed_queries(queries: list[str]) -> np.ndarray:
    """Embed multiple query strings in one model call. Returns an L2-normalised
    matrix with one row per input."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    vecs = model.encode(list(queries), convert_to_numpy=True).astype(np.float32)
    return _l2_normalize(vecs)


def find_similar(
    query: str,
    words: list[str],
    embeddings: np.ndarray,
    threshold: float = 0.41,
    max_results: int | None = None,
    query_vec: np.ndarray | None = None,
) -> list[tuple[str, float]]:
    """Return ``(word, similarity)`` pairs whose cosine similarity to `query`
    is ``>= threshold``, sorted from most to least similar.

    If `query_vec` is provided it is used directly; otherwise the query is
    re-encoded with the model.
    """
    if query_vec is None:
        query_vec = embed_query(query)

    sims = embeddings @ query_vec  # cosine sim because both sides are unit-norm
    mask = sims >= threshold

    matched_indices = np.where(mask)[0]
    matched_sims = sims[matched_indices]
    order = np.argsort(-matched_sims)

    results = [
        (words[matched_indices[i]], float(matched_sims[i]))
        for i in order
    ]
    # Drop an exact self-match if the user typed a word that's in the vocab.
    query_lower = query.strip().lower()
    results = [(w, s) for w, s in results if w != query_lower]

    if max_results is not None:
        results = results[:max_results]
    return results


def _path_to_root(node: int, parent: dict[int, int | None]) -> list[int]:
    chain: list[int] = []
    current: int | None = node
    while current is not None:
        chain.append(current)
        current = parent.get(current)
    return chain


def _reconstruct_path(
    meeting_node: int,
    fwd_parent: dict[int, int | None],
    bwd_parent: dict[int, int | None],
    all_words: list[str],
    all_emb: np.ndarray,
) -> tuple[list[str], list[float]]:
    fwd_chain = _path_to_root(meeting_node, fwd_parent)
    fwd_chain.reverse()  # a -> ... -> meeting

    # bwd_parent[meeting_node] is the node closer to b; walk to b
    bwd_chain: list[int] = []
    current = bwd_parent.get(meeting_node)
    while current is not None:
        bwd_chain.append(current)
        current = bwd_parent.get(current)

    full = fwd_chain + bwd_chain
    path_words = [all_words[i] for i in full]
    step_sims = [
        float(all_emb[full[i - 1]] @ all_emb[full[i]]) for i in range(1, len(full))
    ]
    return path_words, step_sims


def find_shortest_path(
    word_a: str,
    word_b: str,
    words: list[str],
    embeddings: np.ndarray,
    threshold: float = 0.41,
    max_depth: int = 8,
    query_a_vec: np.ndarray | None = None,
    query_b_vec: np.ndarray | None = None,
) -> tuple[list[str], list[float]] | None:
    """Find the shortest chain of words connecting `word_a` to `word_b` such
    that every consecutive pair has cosine similarity ``>= threshold``.

    Uses bidirectional BFS over the implicit graph induced by the threshold.
    Endpoints not in the vocabulary are added as virtual nodes so they can
    still take part in the search.

    Returns ``(path_words, step_similarities)`` where ``path_words`` includes
    both endpoints and ``step_similarities[i]`` is the cosine similarity
    between ``path_words[i]`` and ``path_words[i + 1]``. Returns ``None`` if no
    path is found within ``max_depth`` total edges.
    """
    if query_a_vec is None or query_b_vec is None:
        vecs = embed_queries([word_a, word_b])
        query_a_vec = vecs[0] if query_a_vec is None else query_a_vec
        query_b_vec = vecs[1] if query_b_vec is None else query_b_vec

    a_lower = word_a.strip().lower()
    b_lower = word_b.strip().lower()

    # Reuse vocab indices if the inputs are already in the vocabulary,
    # otherwise append them as virtual nodes.
    word_to_idx = {w: i for i, w in enumerate(words)}
    extra_embs: list[np.ndarray] = []
    extra_words: list[str] = []

    if a_lower in word_to_idx:
        a_idx = word_to_idx[a_lower]
    else:
        extra_embs.append(query_a_vec)
        extra_words.append(a_lower or word_a)
        a_idx = len(words) + len(extra_embs) - 1

    if b_lower in word_to_idx:
        b_idx = word_to_idx[b_lower]
    elif b_lower == a_lower and a_lower not in word_to_idx:
        b_idx = a_idx  # same virtual node
    else:
        extra_embs.append(query_b_vec)
        extra_words.append(b_lower or word_b)
        b_idx = len(words) + len(extra_embs) - 1

    if extra_embs:
        all_emb = np.vstack(
            [embeddings, np.array(extra_embs, dtype=np.float32)]
        ).astype(np.float32)
        all_words = list(words) + extra_words
    else:
        all_emb = embeddings.astype(np.float32, copy=False)
        all_words = list(words)

    if a_idx == b_idx:
        return [all_words[a_idx]], []

    direct_sim = float(all_emb[a_idx] @ all_emb[b_idx])
    if direct_sim >= threshold:
        return [all_words[a_idx], all_words[b_idx]], [direct_sim]

    total_nodes = all_emb.shape[0]
    fwd_visited = np.zeros(total_nodes, dtype=bool)
    bwd_visited = np.zeros(total_nodes, dtype=bool)
    fwd_visited[a_idx] = True
    bwd_visited[b_idx] = True
    fwd_parent: dict[int, int | None] = {a_idx: None}
    bwd_parent: dict[int, int | None] = {b_idx: None}
    fwd_frontier = np.array([a_idx], dtype=np.int64)
    bwd_frontier = np.array([b_idx], dtype=np.int64)

    def expand(
        frontier: np.ndarray,
        visited: np.ndarray,
        parent: dict[int, int | None],
    ) -> np.ndarray:
        # (total_nodes, k) similarity of every node to each frontier member
        sims = all_emb @ all_emb[frontier].T
        max_sim = sims.max(axis=1)
        argmax = sims.argmax(axis=1)
        candidate_mask = (max_sim >= threshold) & (~visited)
        new_indices = np.where(candidate_mask)[0]
        if new_indices.size > 0:
            visited[new_indices] = True
            for ni in new_indices:
                parent[int(ni)] = int(frontier[argmax[ni]])
        return new_indices

    edges_used = 0
    while edges_used < max_depth:
        if fwd_frontier.size == 0 or bwd_frontier.size == 0:
            return None

        expanding_fwd = fwd_frontier.size <= bwd_frontier.size
        if expanding_fwd:
            new_indices = expand(fwd_frontier, fwd_visited, fwd_parent)
            other_visited = bwd_visited
        else:
            new_indices = expand(bwd_frontier, bwd_visited, bwd_parent)
            other_visited = fwd_visited

        edges_used += 1
        if new_indices.size == 0:
            return None

        meet_mask = other_visited[new_indices]
        if meet_mask.any():
            meet_candidates = new_indices[meet_mask]
            best: tuple[list[str], list[float]] | None = None
            best_len: int | None = None
            for m in meet_candidates:
                candidate = _reconstruct_path(
                    int(m), fwd_parent, bwd_parent, all_words, all_emb
                )
                length = len(candidate[0])
                if best_len is None or length < best_len:
                    best_len = length
                    best = candidate
            return best

        if expanding_fwd:
            fwd_frontier = new_indices
        else:
            bwd_frontier = new_indices

    return None
