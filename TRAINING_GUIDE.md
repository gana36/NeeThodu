# Telugu Multimodal LLM — Training Guide

Complete step-by-step guide for formatting data, downloading the base model, and running the two-stage fine-tuning on AWS SageMaker.

---

## Prerequisites

Before starting this guide:
- All 5 datasets downloaded to S3 ✓
- Translation pipeline complete ✓ (3 Telugu JSON files in `s3://neethodu-telugu-llm/translated/`)
- Base model downloaded to S3 ✓

---

## Step 1 — Download Base Model to S3

The base model is **Qwen2.5-VL-7B-Instruct** (~15GB).

The g5.xlarge root volume (30GB) is too small. Use the free 250GB NVMe instance store instead.

### Mount the NVMe instance store

```bash
# Format the NVMe disk
sudo mkfs.ext4 /dev/nvme1n1

# Create mount point
sudo mkdir /data

# Mount the disk to /data
sudo mount /dev/nvme1n1 /data

# Give your user write access
sudo chown ubuntu:ubuntu /data

# Verify — should show ~217GB free at /data
df -h
```

> **How mounting works:**
> `sudo mount /dev/nvme1n1 /data` attaches the physical NVMe disk to the `/data` folder.
> Anything written to `/data` goes to the 232GB NVMe disk, not the 30GB root volume.

### Download the model to /data

```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen2.5-VL-7B-Instruct', repo_type='model', local_dir='/data/qwen25-vl-7b')"
```

### Sync model to S3

```bash
aws s3 sync /data/qwen25-vl-7b s3://neethodu-telugu-llm/models/qwen25-vl-7b/
```

---

## Step 2 — Format Training Data

The translated JSON files need to be formatted into the exact structure that `lmms-finetune` expects before training.

### Install formatting dependencies

```bash
source ~/venv/bin/activate
pip install boto3 tqdm
```

### Run the formatter

```bash
cd ~/NeeThodu/training_pipeline
python3 format_data.py
```

This script:
- Reads translated JSON files from S3
- Converts them to lmms-finetune format
- Splits into Stage 1 and Stage 2 datasets
- Uploads formatted data back to S3

### Expected output in S3

```
s3://neethodu-telugu-llm/
├── training-data/
│   ├── stage1/
│   │   └── stage1_telugu.json     ← 765K image-caption pairs
│   └── stage2/
│       └── stage2_telugu.json     ← 150K VQA instruction pairs
```

---

## Step 3 — Set Up Training Environment

### Install lmms-finetune

```bash
cd /data
git clone https://github.com/zjysteven/lmms-finetune.git
cd lmms-finetune
pip install -e .
pip install qwen-vl-utils
```

### Verify Qwen2.5-VL loads correctly

```bash
python3 -c "
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
model = Qwen2VLForConditionalGeneration.from_pretrained(
    '/data/qwen25-vl-7b',
    torch_dtype='auto',
    device_map='auto'
)
print('Model loaded successfully')
print(f'Parameters: {sum(p.numel() for p in model.parameters())/1e9:.1f}B')
"
```

---

## Step 4 — Stage 1 Training (Connector Alignment)

**Goal:** Teach the MLP connector to link visual tokens to Telugu text.

**What gets trained:** Only the MLP connector layer
**What gets frozen:** Vision encoder + LLM weights
**Data:** 765K Telugu image-caption pairs
**Duration:** ~6 hours on ml.g5.12xlarge

### Stage 1 config

```json
{
    "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
    "model_local_path": "/data/qwen25-vl-7b",
    "data_path": "/opt/ml/input/data/train/stage1_telugu.json",
    "image_folder": "/opt/ml/input/data/images/",
    "output_dir": "/opt/ml/model/stage1",

    "freeze_vision_tower": true,
    "freeze_llm": true,
    "tune_connector": true,

    "num_train_epochs": 1,
    "per_device_train_batch_size": 16,
    "gradient_accumulation_steps": 2,
    "learning_rate": 1e-3,
    "bf16": true,
    "dataloader_num_workers": 4
}
```

### Launch Stage 1 on SageMaker

```python
import sagemaker
from sagemaker.pytorch import PyTorch

estimator = PyTorch(
    entry_point="train.py",
    source_dir="./training_pipeline",
    role="arn:aws:iam::YOUR_ACCOUNT:role/SageMakerRole",
    instance_type="ml.g5.12xlarge",
    instance_count=1,
    framework_version="2.1",
    py_version="py310",
    hyperparameters={"config": "stage1_config.json"},
    use_spot_instances=True,
    max_wait=86400,
)

estimator.fit({
    "train": "s3://neethodu-telugu-llm/training-data/stage1/",
    "images": "s3://neethodu-telugu-llm/raw-data/coco/",
})
```

---

## Step 5 — Stage 2 Training (Instruction Fine-tuning)

**Goal:** Teach the model to follow Telugu instructions about images.

**What gets trained:** LLM via QLoRA + connector
**What gets frozen:** Vision encoder only
**Data:** 150K Telugu VQA/instruction pairs
**Duration:** ~12 hours on ml.g5.12xlarge

### Stage 2 config

```json
{
    "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
    "model_local_path": "/opt/ml/input/data/stage1_checkpoint/",
    "data_path": "/opt/ml/input/data/train/stage2_telugu.json",
    "image_folder": "/opt/ml/input/data/images/",
    "output_dir": "/opt/ml/model/stage2",

    "freeze_vision_tower": true,
    "freeze_llm": false,
    "tune_connector": true,

    "use_lora": true,
    "lora_r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.05,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],

    "num_train_epochs": 2,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "bf16": true,
    "dataloader_num_workers": 4
}
```

### Launch Stage 2 on SageMaker

```python
estimator.fit({
    "train": "s3://neethodu-telugu-llm/training-data/stage2/",
    "images": "s3://neethodu-telugu-llm/raw-data/coco/",
    "stage1_checkpoint": "s3://neethodu-telugu-llm/checkpoints/stage1/",
})
```

---

## Step 6 — Merge LoRA Weights

After Stage 2, merge the LoRA adapter into the base model to get a single deployable model.

```python
from peft import PeftModel
from transformers import Qwen2VLForConditionalGeneration

base_model = Qwen2VLForConditionalGeneration.from_pretrained(
    "/data/qwen25-vl-7b",
    torch_dtype="auto"
)

model = PeftModel.from_pretrained(base_model, "/data/stage2_checkpoint")
merged = model.merge_and_unload()
merged.save_pretrained("/data/telugu-vl-7b-final")

# Upload final model to S3
import subprocess
subprocess.run(["aws", "s3", "sync", "/data/telugu-vl-7b-final",
                "s3://neethodu-telugu-llm/models/telugu-vl-7b-final/"])
```

---

## Step 7 — Evaluate

### Download evaluation benchmarks

```bash
# IndicVisionBench
python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='ai4bharat/IndicVisionBench', repo_type='dataset', local_dir='./indicvisionbench')"

# BharatBench
git clone https://github.com/ola-krutrim/BharatBench.git
```

### Run evaluation

```bash
python3 evaluate.py \
    --model_path /data/telugu-vl-7b-final \
    --benchmark indicvisionbench \
    --language te \
    --output_dir ./eval_results
```

---

## Training Cost Estimate

| Job | Instance | Duration | Spot Cost |
|---|---|---|---|
| Stage 1 (connector) | ml.g5.12xlarge | ~6 hrs | ~$25 |
| Stage 2 (QLoRA) | ml.g5.12xlarge | ~12 hrs | ~$50 |
| Evaluation | ml.g5.2xlarge | ~2 hrs | ~$2 |
| **Total** | | | **~$77** |

---

## Full Training Flow

```
S3: translated/                    S3: models/qwen25-vl-7b/
        ↓                                    ↓
   Format Data                        Load Base Model
        ↓                                    ↓
   stage1_telugu.json    ──────→    Stage 1 Training
                                    (connector only, 6hrs)
                                            ↓
                                    stage1_checkpoint/
                                            ↓
   stage2_telugu.json    ──────→    Stage 2 Training
                                    (QLoRA, 12hrs)
                                            ↓
                                    Merge LoRA weights
                                            ↓
                                 telugu-vl-7b-final/ → S3
                                            ↓
                                       Evaluate
                                  (IndicVisionBench)
```

---

## Troubleshooting

| Error | Fix |
|---|---|
| `No space left on device` | Mount NVMe: `sudo mount /dev/nvme1n1 /data` and use `/data` as working dir |
| NVMe not mounted after reboot | Re-run `sudo mount /dev/nvme1n1 /data` — instance store doesn't persist across reboots |
| OOM during training | Reduce `per_device_train_batch_size` or enable `gradient_checkpointing: true` |
| LoRA merge fails | Ensure base model and adapter were trained with same `lora_target_modules` |
