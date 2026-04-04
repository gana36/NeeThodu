"""
Check translation quality of a checkpoint file.
Reports degenerate translation rate and index_map structure.

Usage:
    python3 check_quality.py --dataset sharegpt4v_mix
"""

import argparse
import json
import os

CACHE_DIR = os.path.expanduser("~/checkpoint_cache")

CHECKPOINTS = {
    "sharegpt4v_mix": "sharegpt4v_mix_checkpoint.json",
    "sharegpt4v_instruct": "sharegpt4v_instruct_checkpoint.json",
    "llava_instruct": "llava_instruct_checkpoint.json",
}

def is_degenerate(text, threshold=0.3):
    words = text.split()
    if len(words) < 10:
        return False
    return len(set(words)) < len(words) * threshold

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=CHECKPOINTS.keys())
    args = parser.parse_args()

    local_path = os.path.join(CACHE_DIR, CHECKPOINTS[args.dataset])
    if not os.path.exists(local_path):
        print(f"Checkpoint not found at {local_path}")
        print("Run inspect_checkpoint.py first to download it.")
        return

    print(f"Loading {local_path} ...")
    with open(local_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts = data["translated_texts"]
    total = len(texts)

    degenerate_indices = []
    empty = 0
    for i, t in enumerate(texts):
        if not t or not t.strip():
            empty += 1
        elif is_degenerate(t):
            degenerate_indices.append(i)

    degenerate = len(degenerate_indices)

    print(f"\n=== Quality Report: {args.dataset} ===")
    print(f"Total segments   : {total:,}")
    print(f"Empty            : {empty:,} ({empty/total*100:.2f}%)")
    print(f"Degenerate       : {degenerate:,} ({degenerate/total*100:.2f}%)")
    print(f"Good             : {total - empty - degenerate:,} ({(total - empty - degenerate)/total*100:.2f}%)")

    print(f"\n=== index_map Structure ===")
    index_map = data.get("index_map", [])
    print(f"Total entries    : {len(index_map):,}")
    print(f"Type             : {type(index_map).__name__}")
    if isinstance(index_map, dict):
        for k, v in list(index_map.items())[:5]:
            print(f"  {k!r}: {v!r}")
    elif isinstance(index_map, list):
        for item in index_map[:5]:
            print(f"  {item!r}")

    if degenerate_indices:
        print(f"\n=== Sample Degenerate Translations ===")
        for idx in degenerate_indices[:5]:
            print(f"\n  [{idx}]: {texts[idx][:200]}")

if __name__ == "__main__":
    main()
