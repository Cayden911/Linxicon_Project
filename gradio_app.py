"""Gradio UI for the Linxicon similarity explorer.

Two tabs share one cached vocabulary embedding index and one cached
SentenceTransformer model:

1. **Find similar words** - given a word, list every vocabulary word at or
   above a cosine similarity threshold (default 41%, the Linxicon "in range"
   cutoff).
2. **Connect two words** - find the shortest chain of words from A to B such
   that every consecutive pair has cosine similarity >= the threshold.

Run it with:

    python gradio_app.py

A browser tab opens automatically. The first launch builds the embedding
index for ~20k common English words (~2 minutes on CPU). Subsequent launches
load the cached index from disk (instant).
"""

from __future__ import annotations

import os
import time

# Same Windows-side mitigations we needed for sentence-transformers under
# Streamlit. Harmless on other platforms; must be set BEFORE torch loads.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

import gradio as gr

from linxicon import (
    INDEX_FILE,
    MODEL_NAME,
    build_index,
    download_word_list,
    find_shortest_path,
    find_similar,
    load_index,
)

# ---------------------------------------------------------------------------
# Lazy singletons for the model and the embedding index. We load them once at
# module import time (via `_warmup` below) so the first user request is fast.
# ---------------------------------------------------------------------------

_MODEL = None
_WORDS: list[str] | None = None
_EMBEDDINGS: np.ndarray | None = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(MODEL_NAME)
    return _MODEL


def _get_index() -> tuple[list[str], np.ndarray]:
    global _WORDS, _EMBEDDINGS
    if _WORDS is None or _EMBEDDINGS is None:
        if INDEX_FILE.exists():
            _WORDS, _EMBEDDINGS = load_index()
        else:
            print("First-run setup: downloading word list and embedding 20k words...")
            print("This takes ~1-3 minutes on CPU and only happens once.")
            words = download_word_list()

            last_print = 0.0

            def progress(done: int, total: int) -> None:
                nonlocal last_print
                now = time.time()
                if now - last_print >= 1.0 or done == total:
                    pct = 100.0 * done / total
                    print(f"  embedded {done}/{total} ({pct:.1f}%)")
                    last_print = now

            _WORDS, _EMBEDDINGS = build_index(words=words, progress_callback=progress)
            print("Index built and cached to data/embeddings.npz.")
    return _WORDS, _EMBEDDINGS


def _encode(query: str) -> np.ndarray:
    model = _get_model()
    vec = model.encode([query], convert_to_numpy=True).astype(np.float32)
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    norm = np.where(norm == 0, 1.0, norm)
    return (vec / norm)[0]


def _encode_batch(queries: list[str]) -> np.ndarray:
    model = _get_model()
    vecs = model.encode(queries, convert_to_numpy=True).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vecs / norms


# ---------------------------------------------------------------------------
# Handlers wired up to the Gradio buttons.
# ---------------------------------------------------------------------------


def handle_find_similar(query: str, threshold_pct: float, max_results: float):
    query = (query or "").strip()
    if not query:
        return [], "Type a word and click **Find similar**."

    words, embeddings = _get_index()
    threshold = threshold_pct / 100.0
    query_vec = _encode(query)

    results = find_similar(
        query,
        words,
        embeddings,
        threshold=threshold,
        max_results=int(max_results),
        query_vec=query_vec,
    )

    if not results:
        return [], (
            f"No words at or above **{threshold_pct:.0f}%** similarity to "
            f"\u201c{query}\u201d. Try lowering the threshold."
        )

    rows = [
        [i + 1, word, f"{sim * 100:.2f}%", round(float(sim), 4)]
        for i, (word, sim) in enumerate(results)
    ]
    msg = (
        f"**{len(rows)}** word{'s' if len(rows) != 1 else ''} at or above "
        f"**{threshold_pct:.0f}%** similarity to \u201c{query}\u201d."
    )
    return rows, msg


def handle_find_path(
    word_a: str,
    word_b: str,
    threshold_pct: float,
    max_depth: float,
):
    word_a = (word_a or "").strip()
    word_b = (word_b or "").strip()
    if not (word_a and word_b):
        return "", [], "Enter both **Word A** and **Word B**, then click **Find connection**."

    words, embeddings = _get_index()
    threshold = threshold_pct / 100.0

    t0 = time.perf_counter()
    query_vecs = _encode_batch([word_a, word_b])
    result = find_shortest_path(
        word_a,
        word_b,
        words,
        embeddings,
        threshold=threshold,
        max_depth=int(max_depth),
        query_a_vec=query_vecs[0],
        query_b_vec=query_vecs[1],
    )
    elapsed = time.perf_counter() - t0

    if result is None:
        msg = (
            f"No chain of length up to **{int(max_depth)}** edges connects "
            f"\u201c{word_a}\u201d and \u201c{word_b}\u201d at \u2265 "
            f"**{threshold_pct:.0f}%** similarity. Try lowering the threshold "
            "or raising the max chain length."
        )
        return "", [], msg

    path_words, step_sims = result
    edge_count = len(step_sims)

    chain_parts: list[str] = []
    for i, w in enumerate(path_words):
        if i == 0:
            label = "Word A"
        elif i == len(path_words) - 1:
            label = "Word B"
        else:
            label = f"Step {i}"
        chain_parts.append(
            "<div style='border:1px solid #444;border-radius:8px;"
            "padding:10px 14px;margin:6px 0;'>"
            f"<b>{label}:</b> <code style='font-size:1.05em'>{w}</code>"
            "</div>"
        )
        if i < edge_count:
            sim_pct = step_sims[i] * 100
            chain_parts.append(
                "<div style='text-align:center;color:#888;margin:2px 0;'>"
                f"&darr; <strong>{sim_pct:.2f}%</strong> similarity"
                "</div>"
            )
    chain_html = "\n".join(chain_parts)

    table = [
        [
            i + 1,
            path_words[i],
            path_words[i + 1],
            f"{step_sims[i] * 100:.2f}%",
            round(float(step_sims[i]), 4),
        ]
        for i in range(edge_count)
    ]
    msg = (
        f"Found a chain with **{edge_count}** step{'s' if edge_count != 1 else ''} "
        f"({len(path_words)} words) in {elapsed:.2f}s."
    )
    return chain_html, table, msg


# ---------------------------------------------------------------------------
# UI layout.
# ---------------------------------------------------------------------------


with gr.Blocks(title="Linxicon explorer", theme=gr.themes.Soft()) as app:
    gr.Markdown(
        f"# Linxicon similarity explorer\n"
        f"Two tools that share an embedding index of ~20,000 common English words, "
        f"computed once with `{MODEL_NAME}` (the same encoder Linxicon uses)."
    )

    with gr.Tabs():
        with gr.Tab("Find similar words"):
            gr.Markdown(
                "Enter a word and see every vocabulary word at or above a cosine "
                "similarity threshold."
            )
            with gr.Row():
                similar_query = gr.Textbox(
                    label="Word",
                    placeholder="e.g. ocean",
                    scale=3,
                )
                similar_threshold = gr.Slider(
                    minimum=0,
                    maximum=100,
                    value=41,
                    step=1,
                    label="Similarity threshold (%)",
                    scale=2,
                )
                similar_max = gr.Number(
                    value=500,
                    precision=0,
                    label="Max results",
                    minimum=10,
                    maximum=5000,
                    scale=1,
                )
            similar_btn = gr.Button("Find similar", variant="primary")
            similar_msg = gr.Markdown()
            similar_table = gr.Dataframe(
                headers=["#", "Word", "Similarity", "Score"],
                datatype=["number", "str", "str", "number"],
                label="Matches",
                wrap=False,
                interactive=False,
            )
            similar_btn.click(
                handle_find_similar,
                inputs=[similar_query, similar_threshold, similar_max],
                outputs=[similar_table, similar_msg],
            )
            # Pressing Enter in the textbox also runs the search.
            similar_query.submit(
                handle_find_similar,
                inputs=[similar_query, similar_threshold, similar_max],
                outputs=[similar_table, similar_msg],
            )

        with gr.Tab("Connect two words"):
            gr.Markdown(
                "Find the shortest chain of words from A to B such that every "
                "consecutive pair has cosine similarity at or above the threshold."
            )
            with gr.Row():
                word_a_box = gr.Textbox(label="Word A", placeholder="e.g. ocean")
                word_b_box = gr.Textbox(label="Word B", placeholder="e.g. mountain")
            with gr.Row():
                connect_threshold = gr.Slider(
                    minimum=0,
                    maximum=100,
                    value=41,
                    step=1,
                    label="Similarity threshold (%)",
                )
                connect_depth = gr.Slider(
                    minimum=2,
                    maximum=12,
                    value=8,
                    step=1,
                    label="Max chain length (edges)",
                )
            connect_btn = gr.Button("Find connection", variant="primary")
            connect_msg = gr.Markdown()
            connect_chain = gr.HTML()
            with gr.Accordion("Step-by-step table", open=False):
                connect_table = gr.Dataframe(
                    headers=["#", "From", "To", "Similarity", "Score"],
                    datatype=["number", "str", "str", "str", "number"],
                    label="Steps",
                    wrap=False,
                    interactive=False,
                )
            connect_btn.click(
                handle_find_path,
                inputs=[word_a_box, word_b_box, connect_threshold, connect_depth],
                outputs=[connect_chain, connect_table, connect_msg],
            )


def _warmup() -> None:
    """Load the index and the model up front so the first user click is fast."""
    print("Loading word index...")
    _get_index()
    print("Loading SentenceTransformer model...")
    _get_model()
    print("Ready.")


if __name__ == "__main__":
    _warmup()
    app.launch(inbrowser=True)
