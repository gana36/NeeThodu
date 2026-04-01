# Telugu Multimodal LLM — Dataset Collection & Translation Setup Guide

Complete step-by-step guide for setting up AWS infrastructure, downloading datasets to S3, and running the English→Telugu translation pipeline.

---

## Overview

```
Phase 1: EC2 (t3.large, no GPU)
  → Download datasets from HuggingFace
  → Upload to S3

Phase 2: EC2 (g5.xlarge, A10G GPU)
  → Install IndicTrans2
  → Translate English captions/instructions to Telugu
  → Save translated datasets back to S3
```

---

## Phase 1: Dataset Collection

### Step 1 — Create S3 Bucket

Go to AWS Console → S3 → Create Bucket:
```
Bucket name: neethodu-telugu-llm
Region:      us-east-1
```

### Step 2 — Create IAM Role for EC2

Go to AWS Console → IAM → Roles → Create Role:
```
Trusted entity: EC2
Policy:         AmazonS3FullAccess
Role name:      ec2-s3-access
```

### Step 3 — Launch Data Collection Instance

Go to AWS Console → EC2 → Launch Instance:
```
AMI:           Amazon Linux 2023
Instance type: t3.large
Storage:       200 GiB gp3
IAM role:      ec2-s3-access (attach before launching)
Key pair:      create or use existing .pem file
Security group: allow SSH port 22 from anywhere
```

> **Important:** Attach the IAM role before launching. Without it the instance cannot access S3.

### Step 4 — SSH Into the Instance

```bash
chmod 400 your-key.pem
ssh -i "your-key.pem" ec2-user@<PUBLIC-IP>
```

> Use the **Public IP**, not the Private IP (172.31.x.x).

### Step 5 — Install Dependencies

```bash
sudo yum install python3-pip -y
sudo pip3 install huggingface_hub datasets
```

If `huggingface-cli` is not found after install:
```bash
# Use python3 directly instead of the CLI
python3 -c "from huggingface_hub import snapshot_download; ..."
```



### Step 6 — Login to HuggingFace

Go to huggingface.co → Settings → Access Tokens → New Token:
```
Type: Read
Name: datasets
```

Login on the instance:
```bash
python3 -c "from huggingface_hub import login; login(token='YOUR_TOKEN_HERE')"
```

### Step 7 — Download Datasets

Download one at a time. Delete local copy after each S3 sync to save disk space.

**LLaVA-Instruct-150K (~1GB):**
```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='liuhaotian/LLaVA-Instruct-150K', repo_type='dataset', local_dir='./llava-instruct')" && aws s3 sync ./llava-instruct s3://neethodu-telugu-llm/raw-data/llava-instruct/ && rm -rf ./llava-instruct
```

**Samanantar (~7.2GB):**
```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='ai4bharat/samanantar', repo_type='dataset', local_dir='./samanantar')" && aws s3 sync ./samanantar s3://neethodu-telugu-llm/raw-data/samanantar/ && rm -rf ./samanantar
```

**IndicCorpV2 Telugu slice:**
```bash
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='ai4bharat/IndicCorpV2', repo_type='dataset', filename='data/te.txt', local_dir='./indiccorpv2')" && aws s3 sync ./indiccorpv2 s3://neethodu-telugu-llm/raw-data/indiccorpv2/ && rm -rf ./indiccorpv2
```

**COCO train2017 images (~18GB):**
```bash
wget http://images.cocodataset.org/zips/train2017.zip
unzip train2017.zip
aws s3 sync ./train2017 s3://neethodu-telugu-llm/raw-data/coco/train2017/
rm -rf train2017 train2017.zip
```

**ShareGPT4V (~2.6GB JSON only — images come from COCO):**
```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Lin-Chen/ShareGPT4V', repo_type='dataset', local_dir='./sharegpt4v')" && aws s3 sync ./sharegpt4v s3://neethodu-telugu-llm/raw-data/sharegpt4v/ && rm -rf ./sharegpt4v
```

### Step 8 — Verify S3 Contents

```bash
aws s3 ls s3://neethodu-telugu-llm/raw-data/ --recursive --human-readable --summarize | tail -5
```

Expected:
```
Total Objects: ~118,441
Total Size:    ~43.6 GiB
```

### Step 9 — Terminate the Instance

Once all datasets are in S3, terminate the instance — you don't need it anymore.
```
EC2 Console → Select instance → Instance State → Terminate
```

---

## Phase 2: Translation Pipeline (English → Telugu)

### Step 1 — Launch GPU Instance

Go to AWS Console → EC2 → Launch Instance:
```
AMI:           Ubuntu Server 24.04 LTS
Instance type: g5.xlarge  (1x NVIDIA A10G, 24GB VRAM)
Storage:       30 GiB gp3 (instance comes with 250GB free NVMe store)
IAM role:      ec2-s3-access
Key pair:      same .pem file
Security group: allow SSH port 22
```

> The g5.xlarge has a **free 250GB NVMe instance store** — use it for working space.

### Step 2 — SSH In

```bash
# Username is ubuntu (not ec2-user) for Ubuntu AMI
ssh -i "your-key.pem" ubuntu@<PUBLIC-IP>
```

### Step 3 — Verify GPU

```bash
nvidia-smi
```

Expected output: NVIDIA A10G, 23028 MiB VRAM, CUDA 12.2

### Step 4 — Clone Repo

```bash
git clone https://github.com/gana36/NeeThodu.git
cd NeeThodu/translation_pipeline
```

### Step 5 — Run Setup Script

```bash
bash setup.sh
```

This does:
- Creates Python virtual environment at `~/venv`
- Installs PyTorch (CUDA 11.8), transformers, boto3, sentencepiece
- Installs IndicTransToolkit

If IndicTransToolkit install fails with "no setup.py found":
```bash
cd /tmp
git clone https://github.com/VarunGumma/IndicTransToolkit
cd IndicTransToolkit
pip install --editable ./
```

If transformers version causes `AttributeError: 'NoneType' object has no attribute 'shape'`:
```bash
pip install "transformers==4.40.0"
```

### Step 6 — Verify Everything Works

```bash
source ~/venv/bin/activate
python3 -c "from IndicTransToolkit import IndicProcessor; from transformers import AutoModelForSeq2SeqLM; import boto3; print('All imports OK')"
```

### Step 7 — Test Translation (2-3 minutes)

Run a quick test before launching the full pipeline:
```bash
source ~/venv/bin/activate
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 translate.py --dataset llava_instruct --batch_size 32
```

Expected:
```
Model loaded on: cuda
GPU memory used by model: 2.2 GB
Translating:   0%| 4/22589 [00:08<15:24:58, 2.46s/batch]
```

If you see OOM error: reduce `--batch_size` to 16 or 8.

Kill test after 2-3 minutes with `Ctrl+C`.

### Step 8 — Launch Full Pipeline (3 Instances in Parallel)

> **What we tried first and why it didn't work:**
>
> - **`torch.compile(model, mode="reduce-overhead")`** — Added to translate.py hoping for a speedup. Made things ~4x *slower* in practice. The benchmark test used identical short sentences so the compiled graph was reused every batch. Real data has variable-length text → different padded shapes every batch → torch.compile recompiles the graph each time, adding ~3-4s of overhead per batch on top of the ~1s generation time. Removed it.
>
> - **Flash Attention (`flash_attention_2`)** — Tried to install `flash-attn` to speed up attention computation. Failed because PyTorch was installed with CUDA 11.8 but the system CUDA toolkit installed via apt was CUDA 12.0 — version mismatch caused the build to fail. Even if it had worked, the translation bottleneck is the generation loop, not attention, so the gain would have been marginal.
>
> - **Single instance sequential run** — With real data (long captions, variable lengths), the actual speed is ~4.5s/batch at batch_size=64, giving ~134 hours for sharegpt4v_mix alone. Running all 3 datasets sequentially on one instance would take ~7.5 days.
>
> **Solution: 3 instances in parallel, one per dataset.**

**Step 8a — Create AMI from the running g5.xlarge**

In EC2 Console: select the running instance → Actions → Image and templates → Create image.
Name it `neethodu-gpu-translation-env`. Wait ~10 minutes for status to change to Available.

**Step 8b — Request vCPU quota increase**

Default limit is 4 vCPUs (= 1 g5.xlarge). To run 3 instances you need 12 vCPUs.

Go to AWS Console → Service Quotas → EC2 → search "Running On-Demand G and VT instances" → Request increase to 12. AWS approves within a few hours.

**Step 8c — Launch 2 more instances from AMI**

Once quota is approved, launch 2 instances from the AMI (My AMIs tab), g5.xlarge, with `ec2-s3-access` IAM role attached.

**Step 8d — Start translation on each instance**

Instance 1 (already running):
```bash
# sharegpt4v_mix is already running
tail -f ~/NeeThodu/translation_pipeline/logs/sharegpt4v_mix.log
```

Instance 2:
```bash
source ~/venv/bin/activate
cd ~/NeeThodu/translation_pipeline
nohup python3 translate.py --dataset sharegpt4v_instruct --batch_size 64 > logs/sharegpt4v_instruct.log 2>&1 &
```

Instance 3:
```bash
source ~/venv/bin/activate
cd ~/NeeThodu/translation_pipeline
nohup python3 translate.py --dataset llava_instruct --batch_size 64 > logs/llava_instruct.log 2>&1 &
```

All 3 write to separate S3 keys so there is no conflict.

**Total wall time: ~5.5 days** (dominated by sharegpt4v_mix at ~134 hours)

### Step 9 — Monitor Progress

```bash
# Individual dataset progress
tail -f ~/translation_pipeline/logs/sharegpt4v_mix.log

# Check S3 for checkpoints (saved every 50K segments)
aws s3 ls s3://neethodu-telugu-llm/checkpoints/translation/

# Check S3 for completed translations
aws s3 ls s3://neethodu-telugu-llm/translated/
```

If process dies, just rerun — it auto-resumes from last checkpoint:
```bash
nohup ./run_all.sh > ~/translation_pipeline/logs/pipeline.log 2>&1 &
```

Check if process is still running after reconnecting:
```bash
ps aux | grep translate.py
```

---

## Final S3 Structure After Both Phases

```
s3://neethodu-telugu-llm/
├── raw-data/
│   ├── coco/train2017/          ← 118K COCO images
│   ├── llava-instruct/          ← LLaVA-Instruct-150K (English)
│   ├── samanantar/              ← English↔Telugu parallel corpus
│   ├── indiccorpv2/te.txt       ← Telugu monolingual text
│   └── sharegpt4v/              ← ShareGPT4V JSON files (English)
│
├── translated/
│   ├── sharegpt4v_mix665k_telugu.json      ← 665K Telugu captions
│   ├── sharegpt4v_instruct_100k_telugu.json ← 100K Telugu VQA
│   └── llava_instruct_150k_telugu.json     ← 150K Telugu instructions
│
└── checkpoints/translation/     ← Auto-saved every 50K segments
```

---

## Cost Summary

| Resource | Duration | Cost |
|---|---|---|
| t3.large (data collection) | ~4-6 hrs | ~$0.50 |
| S3 storage (~50GB) | per month | ~$1.15/month |
| g5.xlarge × 1 (sharegpt4v_mix) | ~134 hrs | ~$135 |
| g5.xlarge × 1 (sharegpt4v_instruct) | ~20 hrs | ~$20 |
| g5.xlarge × 1 (llava_instruct) | ~25 hrs | ~$25 |
| Data transfer EC2→S3 (same region) | — | Free |
| **Total** | | **~$182** |

---

## Troubleshooting

| Error | Fix |
|---|---|
| `ssh: Connection timed out` | Using private IP — use Public IP instead |
| `No module named 'dateutil'` | `sudo yum reinstall python3-dateutil -y` |
| `huggingface-cli: command not found` | Use `python3 -c "from huggingface_hub import ..."` directly |
| `401 Unauthorized` on HuggingFace download | Login with token first |
| `CUDA out of memory` | Reduce `--batch_size` or set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| `AttributeError: NoneType has no attribute shape` | `pip install "transformers==4.40.0"` |
| `no setup.py found` for IndicTransToolkit | Clone `VarunGumma/IndicTransToolkit` and `pip install -e .` |
