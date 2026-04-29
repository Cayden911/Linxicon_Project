"""One-shot script to download the word list and build the embedding index.

Run this once before launching the Streamlit app if you want to avoid the
first-run wait inside the UI:

    python build_index.py
    python build_index.py --vocab-size 30000
"""

from __future__ import annotations

import argparse
import time

from linxicon import build_index, download_word_list


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=20_000,
        help="Number of most-common English words to include (default: 20000).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Embedding batch size (default: 64).",
    )
    args = parser.parse_args()

    print(f"Downloading top {args.vocab_size} words...")
    words = download_word_list(vocab_size=args.vocab_size)
    print(f"  got {len(words)} words.")

    print("Embedding vocabulary with all-MiniLM-L6-v2 (this may take a few minutes)...")
    last_print = 0.0

    def progress(done: int, total: int) -> None:
        nonlocal last_print
        now = time.time()
        if now - last_print >= 1.0 or done == total:
            pct = 100.0 * done / total
            print(f"  {done}/{total}  ({pct:.1f}%)")
            last_print = now

    build_index(words=words, batch_size=args.batch_size, progress_callback=progress)
    print("Done. Index saved to data/embeddings.npz")


if __name__ == "__main__":
    main()
