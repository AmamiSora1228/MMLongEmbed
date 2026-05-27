<div align="center">

# MMLongEmbed

**A Multimodal Long-Context Embedding Benchmark**

Evaluate multimodal embedding models on **text, image, and video**
across long contexts up to **32k tokens**.

</div>

---

## Overview

MMLongEmbed is a unified evaluation framework for benchmarking **multimodal embedding models** in **long-context scenarios**.

It covers **4 task categories and 8 benchmarks**:

- **Visual Grounding**
- **Multi-Source Reasoning**
- **Logical Summarization**
- **Temporal Summarization**

---

## Quick Start

### Installation

```bash
conda create -n mmlongembed python=3.11 -y
conda activate mmlongembed

pip install -e .
pip install flash-attn --no-build-isolation
```

### Run a Single Benchmark

```bash
python -m mmlongembed.eval \
    --model_name_or_path /path/to/Qwen3-VL-Embedding-2B \
    --model_backbone qwen3_vl \
    --gpu_ids 0 \
    --dataset_config configs/log_summar/gov_report.yaml \
    --data_basedir ./data \
    --output_dir outputs/
```

### Main Arguments

| Argument | Description | Default |
|:--|:--|:--|
| `--model_name_or_path` | Model path / HF repo | required |
| `--model_backbone` | Backend name | required |
| `--dataset_config` | YAML config | required |
| `--data_basedir` | Dataset root | `./data/` |
| `--gpu_ids` | GPU IDs | `0` |
| `--dispatch_batch_size` | Dispatch size | `500` |
| `--infer_batch_size` | Forward batch size | `1` |
| `--tensor_parallel_size` | GPUs per worker | `1` |
| `--max_length` | Maximum context length | `32768` |
| `--dtype` | Precision | `bfloat16` |
| `--output_dir` | Save directory | `outputs/` |

### Batch Evaluation

Configure your model paths and GPU IDs in `scripts/eval.sh`, then run:

```bash
bash scripts/eval.sh
```

---

## Benchmarks

| | Category | Benchmark | Retrieval |
|:-:|:--|:--|:--|
| 🔍 | Visual Grounding | **MM-NIAH** | Image → Image |
| 🔍 | Visual Grounding | **NeedleBench** | Text → Text+Image |
| 🧩 | Multi-Source Reasoning | **MMDocRAG** | Text → Text+Image |
| 🧩 | Multi-Source Reasoning | **HotpotQA** | Text → Text |
| 📝 | Logical Summarization | **GovReport** | Text → Text |
| 📝 | Logical Summarization | **MMLongBench** | Text → Image |
| 🎬 | Temporal Summarization | **ActivityNet** | Text → Video |
| 🎬 | Temporal Summarization | **YoukuDC** | Text → Video |

### Context Settings

Most benchmarks provide:

- **Easy / Hard**
- **8k / 16k / 32k**

Visual grounding tasks use a unified file covering all context lengths
(**0.25k → 32k**) and are evaluated under **local retrieval**.

---

## Supported Models

| Model | Size | `--model_backbone` |
|:--|:--|:--|
| Qwen3-VL-Embedding | 2B / 8B | `qwen3_vl` |
| GME-Qwen2-VL-Instruct | 2B / 7B | `gme_qwen2_vl_instruct` |
| RzenEmbed | 8B | `rzen` |
| VLM2Vec V2 | 2B | `vlm2vec_v2` |
| Embed-RL | 2B / 4B | `embed_rl_qwen3_vl` |
| Ops-MM-Embedding-v1 | 2B / 7B | `gme_qwen2_vl_instruct` |

---

## Data Layout

```bash
data/
├── instruction/
│   ├── log_summar/
│   ├── mul_reason/
│   ├── vis_ground/
│   └── tem_summar/
├── images/
└── video/
```

### Available Configs

| Config | Dataset |
|:--|:--|
| `configs/log_summar/gov_report.yaml` | GovReport |
| `configs/log_summar/mmlongbench.yaml` | MMLongBench |
| `configs/mul_reason/mmdocrag.yaml` | MMDocRAG |
| `configs/mul_reason/hotpotqa.yaml` | HotpotQA |
| `configs/vis_ground/mmniah.yaml` | MM-NIAH |
| `configs/vis_ground/needlebench.yaml` | NeedleBench |
| `configs/tem_summar/activitynet.yaml` | ActivityNet |
| `configs/tem_summar/youkudc.yaml` | YoukuDC |

---

## Data Format

Each line contains one JSONL retrieval sample:

```json
{
  "id": "sample_001",
  "instruction_query": "...",
  "instruction_cand": "...",
  "query": [
    {"type": "text", "text": "..."},
    {"type": "image", "image": "a.jpg"}
  ],
  "candidates": [
    [
      {"type": "text", "text": "..."},
      {"type": "image", "image": "b.jpg"}
    ]
  ],
  "metadata": {
    "candidate_ids": ["cand_0"],
    "ground_truth": "cand_0"
  }
}
```

Supported input formats:

- **text**
- **image**
- **interleaved text + image**
- **video as frame sequences**

---

## Output Structure

```bash
outputs/
└── <model_name>/
    └── <category>/
        └── <dataset>/
            └── <subset>/
                ├── qry.jsonl
                ├── cand.jsonl
                ├── metrics.json
                └── details.jsonl
```

### Metrics

- **Hit@k**
- **NDCG@k**
- **MRR@k**
- **Precision@k**
- **Recall@k**

Evaluation settings:

- **global** — rank against all candidates
- **local** — rank within each sample candidate set