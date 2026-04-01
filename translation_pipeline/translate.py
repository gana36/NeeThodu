"""
Telugu Translation Pipeline
Translates English captions/instructions to Telugu using IndicTrans2.

Features:
  - Progress bar via tqdm
  - Checkpointing to S3 every N segments (resume if crashed)
  - float16 model loading to fit on A10G (23GB VRAM)
  - nohup friendly (all output goes to stdout/log file)

Usage:
    # Run in background with nohup
    nohup python3 translate.py --dataset sharegpt4v_mix --batch_size 32 > translate_mix.log 2>&1 &

    # Check progress
    tail -f translate_mix.log

    # Resume after crash (auto-detects checkpoint)
    python3 translate.py --dataset sharegpt4v_mix --batch_size 32
"""

import json
import argparse
import os
import sys
import boto3
import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit import IndicProcessor

# ── Config ────────────────────────────────────────────────────────────────────

S3_BUCKET = "neethodu-telugu-llm"

DATASETS = {
    "sharegpt4v_mix": {
        "s3_key": "raw-data/sharegpt4v/sharegpt4v_mix665k_cap23k_coco-ap9k_lcs3k_sam9k_div2k.json",
        "output_key": "translated/sharegpt4v_mix665k_telugu.json",
        "checkpoint_key": "checkpoints/translation/sharegpt4v_mix_checkpoint.json",
        "type": "sharegpt4v",
    },
    "sharegpt4v_instruct": {
        "s3_key": "raw-data/sharegpt4v/sharegpt4v_instruct_gpt4-vision_cap100k.json",
        "output_key": "translated/sharegpt4v_instruct_100k_telugu.json",
        "checkpoint_key": "checkpoints/translation/sharegpt4v_instruct_checkpoint.json",
        "type": "sharegpt4v",
    },
    "llava_instruct": {
        "s3_key": "raw-data/llava-instruct/llava_instruct_150k.json",
        "output_key": "translated/llava_instruct_150k_telugu.json",
        "checkpoint_key": "checkpoints/translation/llava_instruct_checkpoint.json",
        "type": "llava",
    },
}

MODEL_NAME = "ai4bharat/indictrans2-en-indic-1B"
SRC_LANG   = "eng_Latn"
TGT_LANG   = "tel_Telu"

# ── Logging ───────────────────────────────────────────────────────────────────

def log(msg):
    """Print with flush so nohup log shows output immediately."""
    print(msg, flush=True)

# ── S3 helpers ────────────────────────────────────────────────────────────────

def s3_key_exists(s3, key):
    try:
        s3.head_object(Bucket=S3_BUCKET, Key=key)
        return True
    except:
        return False

def save_checkpoint(s3, checkpoint_key, translated_texts, index_map, next_batch_idx):
    """Save translation progress to S3."""
    checkpoint = {
        "next_batch_idx": next_batch_idx,
        "translated_count": len(translated_texts),
        "translated_texts": translated_texts,
        "index_map": [list(x) for x in index_map[:len(translated_texts)]],
    }
    local_path = "/tmp/checkpoint.json"
    with open(local_path, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, ensure_ascii=False)
    s3.upload_file(local_path, S3_BUCKET, checkpoint_key)
    log(f"  [checkpoint] Saved {len(translated_texts)} translations to S3")

def load_checkpoint(s3, checkpoint_key):
    """Load existing checkpoint from S3 if it exists."""
    if not s3_key_exists(s3, checkpoint_key):
        return None
    local_path = "/tmp/checkpoint.json"
    s3.download_file(S3_BUCKET, checkpoint_key, local_path)
    with open(local_path) as f:
        checkpoint = json.load(f)
    log(f"  [resume] Found checkpoint: {checkpoint['translated_count']} segments already translated")
    return checkpoint

# ── Load model ────────────────────────────────────────────────────────────────

def load_model():
    log("Loading IndicTrans2 model (float16)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    ip = IndicProcessor(inference=True)
    log(f"Model loaded on: {device}")
    if device == "cuda":
        allocated = torch.cuda.memory_allocated() / 1e9
        log(f"GPU memory used by model: {allocated:.1f} GB")
    return tokenizer, model, ip

# ── Translate ─────────────────────────────────────────────────────────────────

def translate_batch(texts, tokenizer, model, ip, batch_size, s3, checkpoint_key,
                    index_map, resume_from=0, checkpoint_every=50000):
    device = next(model.parameters()).device
    results = []
    total = len(texts)

    pbar = tqdm(
        range(resume_from, total, batch_size),
        initial=resume_from // batch_size,
        total=(total + batch_size - 1) // batch_size,
        desc="Translating",
        unit="batch",
        file=sys.stdout,
        dynamic_ncols=True,
    )

    for i in pbar:
        batch = texts[i: i + batch_size]
        batch = [t if t.strip() else " " for t in batch]

        try:
            inputs = ip.preprocess_batch(batch, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
            enc = tokenizer(
                inputs,
                truncation=True,
                padding="longest",
                max_length=256,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                out = model.generate(
                    **enc,
                    num_beams=1,
                    do_sample=False,
                    max_new_tokens=256,
                )

            decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
            decoded = ip.postprocess_batch(decoded, lang=TGT_LANG)
            results.extend(decoded)

        except torch.cuda.OutOfMemoryError:
            log(f"\n[OOM] Batch {i} caused OOM — skipping and continuing")
            torch.cuda.empty_cache()
            results.extend([""] * len(batch))

        # Update progress bar with segment count
        pbar.set_postfix({"segments": len(results) + resume_from})

        # Save checkpoint every N segments
        if (len(results) + resume_from) % checkpoint_every < batch_size:
            save_checkpoint(s3, checkpoint_key, results, index_map, i + batch_size)

    return results

# ── Extract text fields ───────────────────────────────────────────────────────

def extract_texts_sharegpt4v(data):
    texts = []
    index_map = []
    for i, item in enumerate(data):
        for j, conv in enumerate(item.get("conversations", [])):
            val = conv.get("value", "")
            clean = val.replace("<image>", "").strip()
            if clean:
                texts.append(clean)
                index_map.append((i, j, "value"))
    return texts, index_map

def extract_texts_llava(data):
    texts = []
    index_map = []
    for i, item in enumerate(data):
        for j, conv in enumerate(item.get("conversations", [])):
            val = conv.get("value", "").replace("<image>", "").strip()
            if val:
                texts.append(val)
                index_map.append((i, j, "value"))
    return texts, index_map

def reconstruct(data, all_translated, all_index_map):
    translated_map = {str(tuple(im)): t for im, t in zip(all_index_map, all_translated)}
    for i, item in enumerate(data):
        for j, conv in enumerate(item.get("conversations", [])):
            key = str((i, j, "value"))
            if key in translated_map:
                original = conv.get("value", "")
                prefix = "<image>\n" if original.startswith("<image>") else ""
                conv["value"] = prefix + translated_map[key]
    return data

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS.keys())
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--checkpoint_every", type=int, default=50000,
                        help="Save checkpoint to S3 every N segments")
    args = parser.parse_args()

    cfg = DATASETS[args.dataset]
    s3 = boto3.client("s3")

    log(f"=== Telugu Translation Pipeline ===")
    log(f"Dataset: {args.dataset}")
    log(f"Batch size: {args.batch_size}")
    log(f"Checkpoint every: {args.checkpoint_every} segments")

    # Check if already complete
    if s3_key_exists(s3, cfg["output_key"]):
        log(f"Output already exists at s3://{S3_BUCKET}/{cfg['output_key']} — skipping.")
        return

    # Download dataset from S3
    log(f"Downloading {cfg['s3_key']} from S3...")
    local_input = f"/tmp/{args.dataset}_input.json"
    s3.download_file(S3_BUCKET, cfg["s3_key"], local_input)
    with open(local_input) as f:
        data = json.load(f)
    log(f"Loaded {len(data)} items")

    # Extract texts
    if cfg["type"] == "sharegpt4v":
        texts, index_map = extract_texts_sharegpt4v(data)
    else:
        texts, index_map = extract_texts_llava(data)
    log(f"Total text segments to translate: {len(texts)}")

    # Check for existing checkpoint (resume support)
    resume_from = 0
    already_translated = []
    checkpoint = load_checkpoint(s3, cfg["checkpoint_key"])
    if checkpoint:
        resume_from = checkpoint["next_batch_idx"]
        already_translated = checkpoint["translated_texts"]
        log(f"Resuming from segment {resume_from}")

    # Load model
    tokenizer, model, ip = load_model()

    # Translate
    new_translations = translate_batch(
        texts, tokenizer, model, ip,
        batch_size=args.batch_size,
        s3=s3,
        checkpoint_key=cfg["checkpoint_key"],
        index_map=index_map,
        resume_from=resume_from,
        checkpoint_every=args.checkpoint_every,
    )

    all_translated = already_translated + new_translations
    log(f"Translation complete. Total segments: {len(all_translated)}")

    # Reconstruct dataset
    data = reconstruct(data, all_translated, index_map)

    # Save output locally then upload
    local_output = f"/tmp/{args.dataset}_telugu.json"
    log(f"Saving output locally to {local_output}...")
    with open(local_output, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    log(f"Uploading to s3://{S3_BUCKET}/{cfg['output_key']}...")
    s3.upload_file(local_output, S3_BUCKET, cfg["output_key"])
    log("Done!")


if __name__ == "__main__":
    main()
