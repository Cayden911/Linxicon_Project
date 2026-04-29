# Linxicon similarity explorer

A small [Gradio](https://www.gradio.app/) app with two tools, both built on
the sentence encoder Linxicon uses
([`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)):

1. **Find similar words** - given a word, list every vocabulary word whose
   cosine similarity to your input is at or above a threshold (default 41% to
   match the Linxicon "in range" cutoff).
2. **Connect two words** - given two words, find the shortest chain of words
   linking them where every consecutive pair has cosine similarity at or
   above the threshold. Implemented as a bidirectional BFS over the implicit
   threshold graph.

## How it works

1. On first run, the app downloads the top 20,000 most common English words
   (from Norvig's word frequency list) and computes a 384-dimensional
   embedding for each one with `all-MiniLM-L6-v2`.
2. Embeddings are L2-normalised and cached to `data/embeddings.npz` so the
   one-time build only happens once. With unit-norm vectors, cosine
   similarity is just a dot product.
3. **Find similar** is a single matrix-vector multiply: `embeddings @ q`,
   then a threshold compare and sort.
4. **Connect two words** is a bidirectional BFS where edges connect any pair
   with cosine similarity `>= threshold`. Each frontier expansion is one
   matrix multiply against the precomputed embeddings.

## Setup

You need Python 3.10+.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

(On macOS/Linux: `source .venv/bin/activate`.)

## Run the app

```powershell
python gradio_app.py
```

A browser tab opens automatically at `http://127.0.0.1:7860`. The first
launch builds the embedding index for ~20,000 words (a few minutes on CPU).
Subsequent launches load the cached index from disk almost instantly.

## Optional: pre-build the index ahead of time

```powershell
python build_index.py
# or with a different vocabulary size
python build_index.py --vocab-size 30000
```

## Files

| Path | What it does |
| --- | --- |
| `gradio_app.py` | Gradio UI; entry point. |
| `linxicon.py` | Framework-agnostic core: word list download, embedding index, similarity search, shortest-path BFS. |
| `build_index.py` | CLI helper to pre-build the cached embedding index. |
| `data/words.txt` | Cached vocabulary (created on first run). |
| `data/embeddings.npz` | Cached normalised embeddings (created on first run). |

## Notes

- Cosine similarity is shown as a percentage (`sim * 100`). 41% therefore
  corresponds to a cosine similarity of `0.41`.
- The vocabulary is filtered to lowercase alphabetic words 2-20 characters
  long. If you want a different vocabulary, replace `data/words.txt` with
  your own (one word per line) and delete `data/embeddings.npz` to force a
  rebuild.
- Model download is handled by `sentence-transformers` /
  `huggingface_hub` and is cached under your user's Hugging Face cache
  directory (`%USERPROFILE%\.cache\huggingface` on Windows).
- On Windows the app sets a few environment variables at startup
  (`KMP_DUPLICATE_LIB_OK`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`) to avoid
  OpenMP DLL conflicts that sometimes silently kill Python on first
  inference. They're harmless on other platforms.
