"""
Inspect a translation checkpoint from S3.
Downloads the checkpoint on first run, uses local cache after that.

Usage:
    python3 inspect_checkpoint.py --dataset sharegpt4v_mix
    python3 inspect_checkpoint.py --dataset sharegpt4v_mix --samples 5
    python3 inspect_checkpoint.py --dataset sharegpt4v_mix --redownload
"""

import argparse
import json
import os
import boto3

S3_BUCKET = "neethodu-telugu-llm"
CACHE_DIR = os.path.expanduser("~/checkpoint_cache")

CHECKPOINTS = {
    "sharegpt4v_mix": "checkpoints/translation/sharegpt4v_mix_checkpoint.json",
    "sharegpt4v_instruct": "checkpoints/translation/sharegpt4v_instruct_checkpoint.json",
    "llava_instruct": "checkpoints/translation/llava_instruct_checkpoint.json",
}

TOTALS = {
    "sharegpt4v_mix": 6_888_010,
    "sharegpt4v_instruct": None,
    "llava_instruct": None,
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=CHECKPOINTS.keys())
    parser.add_argument("--samples", type=int, default=3, help="Number of sample items to print")
    parser.add_argument("--redownload", action="store_true", help="Force re-download even if cached")
    args = parser.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)
    key = CHECKPOINTS[args.dataset]
    local_path = os.path.join(CACHE_DIR, os.path.basename(key))

    if os.path.exists(local_path) and not args.redownload:
        print(f"Using cached file: {local_path}")
    else:
        print(f"Downloading s3://{S3_BUCKET}/{key} ...")
        s3 = boto3.client("s3")
        s3.download_file(S3_BUCKET, key, local_path)
        print(f"Saved to {local_path}")

    print("Loading JSON ...")
    with open(local_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"\n=== Checkpoint Stats ===")
    print(f"Type      : {type(data).__name__}")

    if isinstance(data, dict):
        print(f"Keys      : {list(data.keys())}")
        # Common checkpoint format: {"translated_segments": int, "results": [...]}
        for k, v in data.items():
            if isinstance(v, list):
                print(f"  {k}: {len(v)} items")
            else:
                print(f"  {k}: {v}")
        # Try to find the main list
        items = None
        for k, v in data.items():
            if isinstance(v, list) and len(v) > 0:
                items = v
                break
    elif isinstance(data, list):
        items = data
        print(f"Items     : {len(data)}")
        if TOTALS.get(args.dataset):
            pct = len(data) / TOTALS[args.dataset] * 100
            print(f"Coverage  : {pct:.1f}% of {TOTALS[args.dataset]:,} total segments")
    else:
        print(f"Value     : {str(data)[:200]}")
        items = None

    if items:
        print(f"\n=== Sample Items (first {args.samples}) ===")
        for i, item in enumerate(items[:args.samples]):
            print(f"\n--- Item {i+1} ---")
            print(json.dumps(item, ensure_ascii=False, indent=2)[:800])

        print(f"\n=== Sample Items (last {args.samples}) ===")
        for i, item in enumerate(items[-args.samples:]):
            print(f"\n--- Item {len(items) - args.samples + i + 1} ---")
            print(json.dumps(item, ensure_ascii=False, indent=2)[:800])


if __name__ == "__main__":
    main()
