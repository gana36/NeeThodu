# Telugu Multimodal LLM — Resources & References

A curated list of all datasets, models, tools, papers, and AWS references for building a Telugu multimodal LLM (text + image input, text output).

---

## Base Models

| Model | Size Options | Notes | Link |
|---|---|---|---|
| **Qwen2.5-VL** ⭐ Recommended | 3B, 7B, 32B, 72B | Best multilingual + fine-tuning tooling. Use 7B. | [HuggingFace](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| **InternVL2.5** | 1B, 2B, 4B, 8B, 14B, 38B, 78B | Strong vision encoder (InternViT-6B). Use 8B. | [GitHub](https://github.com/OpenGVLab/InternVL) |
| **PaliGemma 2** | 3B, 10B, 28B | Pre-trained on multilingual WebLI dataset. Good for captioning. | [HuggingFace Blog](https://huggingface.co/blog/paligemma2) |
| **LLaVA-OneVision** | 7B, 72B | Mature ecosystem, Qwen2 backbone for multilingual support. | [HuggingFace](https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-si) |
| **Chitrarth-1** (reference) | — | Built specifically for 10 Indian languages including Telugu. Reference architecture. | [Model Page](https://ai-labs.olakrutrim.com/models/Chitrarth-1) · [Paper](https://arxiv.org/abs/2502.15392) |

---

## Datasets

### Text Datasets (Telugu / Indic)

| Dataset | Description | Size | Link |
|---|---|---|---|
| **IndicCorpV2** | Largest monolingual Indic corpus, 24 languages including Telugu | 20.9B tokens total | [HuggingFace](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) |
| **Samanantar** | Parallel corpus — English ↔ Telugu sentence pairs | 49.7M pairs | [HuggingFace](https://huggingface.co/datasets/ai4bharat/samanantar) · [Website](https://indicnlp.ai4bharat.org/samanantar/) |
| **IndicLLMSuite** | 251B tokens + 74.8M instruction-response pairs across 22 Indic languages | 74.8M instruction pairs | [GitHub](https://github.com/AI4Bharat/IndicLLMSuite) · [Paper](https://arxiv.org/abs/2403.06350) |
| **Navarasa 2.0** | Telugu instruction-tuning data (~650K samples across 15 Indian languages) | ~650K samples | [HuggingFace](https://huggingface.co/collections/Telugu-LLM-Labs/navarasa-20-models-65f7c72addf0619cb0991309) |
| **Telugu Wikipedia Dump** | ~90K articles, ~280M tokens | ~280M tokens | [Wikimedia Dumps](https://dumps.wikimedia.org/tewiki/) |

### Multimodal / Image-Text Datasets

| Dataset | Description | Size | Link |
|---|---|---|---|
| **ShareGPT4V-PT** | High-quality GPT-4V image captions — translate to Telugu via IndicTrans2 | 1.2M pairs | [HuggingFace](https://huggingface.co/datasets/Lin-Chen/ShareGPT4V) |
| **LLaVA-Instruct-150K** | Visual instruction tuning data — translate to Telugu | 150K pairs | [HuggingFace](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) |
| **Chitrakshara** (Krutrim) | 193M images + 50M multilingual docs from Common Crawl, 11 Indian languages | 193M images | [Paper](https://arxiv.org/abs/2603.23521) |
| **COCO Captions** | 330K image-caption pairs — translate to Telugu | 330K pairs | [Website](https://cocodataset.org/) |
| **Cauldron** | 50 bundled VLM tasks in one HuggingFace dataset | 50 tasks | [HuggingFace](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron) |
| **Telugu Image Caption Dataset** | Native Telugu image-caption dataset | — | [FutureBee AI](https://www.futurebeeai.com/dataset/multi-modal-dataset/telugu-image-caption-dataset) |
| **Flickr8k / Flickr30k (translated)** | Translated to Telugu in prior research — reproducible with IndicTrans2 | 8K / 30K pairs | [Paper](https://www.researchgate.net/publication/374309850) |

### Benchmarks / Evaluation

| Benchmark | Description | Coverage | Link |
|---|---|---|---|
| **IndicVisionBench** ⭐ | 5K images, 37K+ QA pairs, 13 cultural topics, VQA + OCR + MT | 10 Indic languages incl. Telugu | [Paper](https://arxiv.org/abs/2511.04727) |
| **BharatBench** | Indic-MMVet, Indic-LLaVABench, Indic-POPE | 10 Indic languages incl. Telugu | [GitHub](https://github.com/ola-krutrim/BharatBench) |
| **MILU** | Multi-task Indic Language Understanding (text) | 11 languages incl. Telugu | [GitHub](https://github.com/AI4Bharat/MILU) |
| **IndicGenBench** | Summarization, MT, QA, cross-lingual QA (text only) | 29 Indic languages | [GitHub](https://github.com/google-research-datasets/indic-gen-bench) |

---

## Tools & Frameworks

### Training

| Tool | Purpose | Link |
|---|---|---|
| **lmms-finetune** ⭐ | Fine-tuning framework for Qwen2.5-VL, InternVL, LLaVA, PaliGemma. Supports LoRA/QLoRA/full FT. | [GitHub](https://github.com/zjysteven/lmms-finetune) |
| **Qwen-VL-Series-Finetune** | Dedicated fine-tuning repo for Qwen2-VL family | [GitHub](https://github.com/2U1/Qwen-VL-Series-Finetune) |
| **HuggingFace TRL** | General RLHF + SFT training library. Has Qwen2-VL-7B cookbook. | [Cookbook](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl) |
| **bitsandbytes** | 4-bit/8-bit quantization for QLoRA | [GitHub](https://github.com/TimDettmers/bitsandbytes) |
| **PEFT** | LoRA adapter library (HuggingFace) | [GitHub](https://github.com/huggingface/peft) |

### Data Pipeline

| Tool | Purpose | Link |
|---|---|---|
| **IndicTrans2** ⭐ | Best open-source English→Telugu translation. Outperforms Google Translate for Indic languages. | [GitHub](https://github.com/AI4Bharat/IndicTrans2) |
| **LabelStudio** | Open-source annotation interface for image-caption labeling | [GitHub](https://github.com/HumanSignal/label-studio) |
| **trafilatura** | Web scraping tool for extracting clean text from Telugu news sites | [GitHub](https://github.com/adbar/trafilatura) |
| **fastText lid.176** | Language identification — verify output is Telugu script | [Download](https://fasttext.cc/docs/en/language-identification.html) |
| **mwparserfromhell** | Parse MediaWiki dumps to extract Telugu Wikipedia image-caption pairs | [GitHub](https://github.com/earwig/mwparserfromhell) |
| **datasketch MinHash** | Near-duplicate removal across large datasets | [GitHub](https://github.com/ekzhu/datasketch) |
| **datasets (HuggingFace)** | Dataset management, streaming, formatting for training | [Docs](https://huggingface.co/docs/datasets) |

---

## AWS Resources

### Instance Pricing Guide (SageMaker, US-East)

| Instance | GPUs | GPU VRAM | On-Demand/hr | Use Case |
|---|---|---|---|---|
| `ml.g5.2xlarge` | 1x A10G | 24 GB | ~$1.52 | QLoRA experiments (7B model) |
| `ml.g5.4xlarge` | 1x A10G | 24 GB | ~$2.03 | LoRA experiments (7B model) |
| `ml.g5.12xlarge` | 4x A10G | 96 GB | ~$7.09 | LoRA production (7B) or 13B |
| `ml.g5.48xlarge` | 8x A10G | 192 GB | ~$16.29 | Full fine-tuning (7B) or 34B LoRA |
| `ml.p4d.24xlarge` | 8x A100 40GB | 320 GB | ~$37.69 | 70B LoRA or large-scale runs |

> **Tip:** Use Spot Instances for 60–70% cost savings. Enable SageMaker Managed Spot Training in your training job config.

### Estimated Cost Breakdown

| Task | Instance | Duration | Approx. Cost (Spot) |
|---|---|---|---|
| Data preprocessing + IndicTrans2 translation | ml.m5.4xlarge | 20–40 hrs | $30–60 |
| Stage 1: Connector pre-training (500K pairs) | ml.g5.2xlarge | 6 hrs | $3–5 |
| Stage 2: QLoRA instruction tuning (100K pairs) | ml.g5.2xlarge | 12 hrs | $6–10 |
| Production LoRA run (500K pairs, full dataset) | ml.g5.12xlarge | 24 hrs | $50–80 |
| Evaluation + iteration (5–10 runs) | ml.g5.2xlarge | ~30 hrs | $15–25 |
| **Total estimate** | | | **~$100–180** |

### AWS Documentation

| Resource | Link |
|---|---|
| SageMaker Pricing | [aws.amazon.com/sagemaker/ai/pricing](https://aws.amazon.com/sagemaker/ai/pricing/) |
| Fine-Tune LLMs on SageMaker (2024 guide) | [philschmid.de](https://www.philschmid.de/sagemaker-train-evalaute-llms-2024) |
| SageMaker Managed Spot Training | [AWS Docs](https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html) |
| SageMaker JumpStart | [AWS Docs](https://docs.aws.amazon.com/sagemaker/latest/dg/studio-jumpstart.html) |
| SageMaker HyperPod | [AWS Blog](https://aws.amazon.com/blogs/machine-learning/speed-up-your-cluster-procurement-time-with-amazon-sagemaker-hyperpod-training-plans/) |

---

## Key Papers

| Paper | Relevance | Link |
|---|---|---|
| **Chitrarth: Bridging Vision and Language for a Billion People** | Reference architecture for Indic multimodal LLM — closest to what you're building | [arXiv 2502.15392](https://arxiv.org/abs/2502.15392) |
| **IndicLLMSuite** | Building instruction datasets for 22 Indic languages | [arXiv 2403.06350](https://arxiv.org/abs/2403.06350) |
| **IndicVisionBench** | Evaluation benchmark for Indian VLMs | [arXiv 2511.04727](https://arxiv.org/abs/2511.04727) |
| **Qwen2.5-VL Technical Report** | Base model architecture and capabilities | [arXiv 2502.13923](https://arxiv.org/abs/2502.13923) |
| **InternVL2.5** | Alternative base model — strong vision encoder | [arXiv 2412.05271](https://arxiv.org/abs/2412.05271) |
| **Non-English Image Captioning Survey** | Overview of multilingual image captioning datasets | [arXiv 2407.09495](https://arxiv.org/abs/2407.09495) |
| **Chitrakshara Dataset** | Large-scale Indic multimodal dataset methodology | [arXiv 2603.23521](https://arxiv.org/abs/2603.23521) |

---

## Telugu LLM Community & Prior Work

| Project | Description | Link |
|---|---|---|
| **Telugu-LLM-Labs** | Telugu-focused LLM research — Navarasa models (Gemma fine-tuned on Telugu) | [HuggingFace](https://huggingface.co/Telugu-LLM-Labs) |
| **AI4Bharat** | Primary research group for Indic NLP — IndicBERT, IndicBART, IndicTrans, IndicLLM | [Website](https://ai4bharat.iitm.ac.in/) · [GitHub](https://github.com/AI4Bharat) |
| **Krutrim AI Labs** | Built Chitrarth-1 (Indian multimodal LLM) and Chitrakshara dataset | [Website](https://ai-labs.olakrutrim.com/) |

---

## Recommended Learning Order

1. Read the **Chitrarth paper** (arXiv 2502.15392) — this is the closest reference to your goal
2. Set up **IndicTrans2** locally and test English→Telugu translation quality
3. Explore **IndicVisionBench** to understand what good evaluation looks like
4. Study **lmms-finetune** README and run the Qwen2.5-VL example
5. Download a small subset of **ShareGPT4V-PT**, translate it, and do a quick QLoRA test run
