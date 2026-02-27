"""Load and explore the WikiText-2 dataset (wikitext-2-v1)."""

from __future__ import annotations

from datasets import load_dataset


WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_2_V1 = "wikitext-2-v1"


def load_wikitext2():
    """Load the full WikiText-2 dataset (all splits)."""
    return load_dataset(WIKITEXT_REPO, WIKITEXT_2_V1)


def explore() -> None:
    """Print dataset config, row counts per split, and sample rows."""
    print("Loading WikiText-2 (wikitext-2-v1)...")
    data = load_wikitext2()

    print("\n--- Dataset config ---")
    print(f"  Repository: {WIKITEXT_REPO}")
    print(f"  Config:     {WIKITEXT_2_V1}")

    print("\n--- Rows per split ---")
    total = 0
    for split_name, split_data in data.items():
        n = len(split_data)
        total += n
        print(f"  {split_name}: {n:,} rows")
    print(f"  Total:      {total:,} rows")

    print("\n--- Sample rows (train, first 5 non-empty) ---")
    train = data["train"]
    count = 0
    for row in train:
        if count >= 5:
            break
        text = row.get("text", "").strip()
        if not text:
            continue
        preview = text[:80] + "..." if len(text) > 80 else text
        print(f"  [{count + 1}] {preview}")
        count += 1

    print("\nDone.")


def main() -> None:
    explore()


if __name__ == "__main__":
    main()
