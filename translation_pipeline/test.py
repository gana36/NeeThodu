"""
Benchmark script to compare normal attention vs flash attention speed.
Run this before starting the full translation to find the fastest config.

Usage:
    python3 test.py
"""

import time
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit import IndicProcessor

MODEL_NAME = "ai4bharat/indictrans2-en-indic-1B"
BATCH_SIZE = 64
TEST_TEXTS = ["A dog playing in the park with its owner on a sunny day"] * BATCH_SIZE

def benchmark(attn_impl=None):
    label = attn_impl if attn_impl else "normal"
    print(f"\n=== Testing: {label} attention ===")

    kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.float16,
    }
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, **kwargs).to("cuda").eval()
    ip = IndicProcessor(inference=True)

    # Warmup run
    inputs = ip.preprocess_batch(TEST_TEXTS[:4], src_lang="eng_Latn", tgt_lang="tel_Telu")
    enc = tokenizer(inputs, truncation=True, padding="longest", max_length=256, return_tensors="pt").to("cuda")
    with torch.no_grad():
        model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=256)

    # Timed run
    t1 = time.time()
    inputs = ip.preprocess_batch(TEST_TEXTS, src_lang="eng_Latn", tgt_lang="tel_Telu")
    t2 = time.time()
    enc = tokenizer(inputs, truncation=True, padding="longest", max_length=256, return_tensors="pt").to("cuda")
    t3 = time.time()
    with torch.no_grad():
        out = model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=256)
    t4 = time.time()

    total = t4 - t1
    batches_per_hour = 3600 / total
    segments_per_hour = batches_per_hour * BATCH_SIZE
    total_hours = 6888010 / segments_per_hour

    print(f"  preprocess : {t2-t1:.3f}s")
    print(f"  tokenize   : {t3-t2:.3f}s")
    print(f"  generate   : {t4-t3:.3f}s")
    print(f"  total/batch: {total:.3f}s")
    print(f"  Estimated time for 6.8M segments: {total_hours:.1f} hours")

    del model
    torch.cuda.empty_cache()

    return total

# Run normal attention
t_normal = benchmark(attn_impl=None)

# Try flash attention
try:
    t_flash = benchmark(attn_impl="flash_attention_2")
    improvement = ((t_normal - t_flash) / t_normal) * 100
    print(f"\n=== Summary ===")
    print(f"Normal attention : {t_normal:.3f}s/batch")
    print(f"Flash attention  : {t_flash:.3f}s/batch")
    print(f"Improvement      : {improvement:.1f}% faster")
except Exception as e:
    print(f"\nFlash attention failed: {e}")
    print("Install with: pip install flash-attn --no-build-isolation")