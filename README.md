# MMLongEmbed

<p align="center">
  <strong>Multimodal Long-Context Embedding Evaluation Framework</strong>
</p>

MMLongEmbed is a benchmarking framework for evaluating multimodal long-context embedding models. It supports context lengths up to **32k tokens** across text, image, and video modalities, covering 8+ tasks in 4 categories with 11+ model backbones.

## Task Categories

| Category | Tasks | Description |
|----------|-------|-------------|
| **Visual Grounding** | NeedleBench, MM-NIAH | Locate relevant visual information in long contexts |
| **Multi-Source Reasoning** | MMDocRAG, HotpotQA | Synthesize answers from multiple documents/images |
| **Logical Summarization** | LongBench, MMLongBench | Condense long multimodal documents |
| **Temporal Summarization** | YoukuDC, ActivityNetCaptions | Summarize video content over time |

Each task is evaluated at multiple context lengths: **1k, 2k, 4k, 8k, 16k, 32k tokens**.

## Supported Models

| Model | Backend Key |
|-------|-------------|
| Qwen3-VL-Embedding (2B/8B) | `qwen3_vl` |
| GME-Qwen2-VL-Instruct (2B/7B) | `gme_qwen2_vl_instruct` |
| E5-Omni (7B) | `e5_omni` |
| Jina Embeddings V4 | `jina_embeddings_v4` |
| MM-Embed | `mm_embed` |
| RzenEmbed | `rzen_embed` |
| VLM2Vec V2 | `vlm2vec_v2` |
| Ume-R1 | `ume_r1` |
| Embed-RL | `embed_rl` |

## Installation

```bash
# Clone and enter the repository
git clone <repo-url>
cd MMLongEmbed

# Create conda environment (recommended)
conda create -n mmlongembed python=3.11 -y
conda activate mmlongembed

# Install PyTorch (see https://pytorch.org for your CUDA version)
pip install torch>=2.5.0 torchvision

# Install MMLongEmbed and dependencies
pip install -e .
pip install flash-attn --no-build-isolation
```

### Key Dependencies

- Python >= 3.10
- PyTorch >= 2.5.0
- transformers >= 4.45.0
- flash-attn (for efficient attention)
- See `pyproject.toml` for full list

## Quick Start

### 1. Prepare Data

Place datasets under `data/instruction/` with the following structure:

```
data/
├── instruction/
│   ├── log_summar/        # Logical summarization tasks
│   │   ├── mmlongbench/
│   │   └── gov_report/
│   ├── mul_reason/        # Multi-source reasoning
│   │   ├── mmdocrag/
│   │   └── hotpotqa/
│   ├── vis_ground/        # Visual grounding
│   │   ├── mminah/
│   │   └── needlebench/
│   └── tem_summar/        # Temporal summarization
│       ├── activitynet/
│       └── youkudc/
├── images/                # Image assets
└── video/                 # Video frame assets (tem_summar)
```

Each task directory contains JSONL files with query-candidate pairs. See `configs/` for task-specific YAML configurations.

### 2. Run Evaluation

Single model on a single task:

```bash
python -m mmlongembed.eval \
    --model_name_or_path Qwen/Qwen3-VL-Embedding-2B \
    --model_backbone qwen3_vl \
    --gpu_ids 0,1,2,3 \
    --dataset_config configs/log_summar/gov_report.yaml \
    --data_basedir ./data/ \
    --output_dir outputs/
```

> **Note**: `--data_basedir ./data/` points to the `data/` directory containing `instruction/` and `images/`/`video/` subdirectories. Each config's `anno_dir` and `image_dir` are resolved relative to this base.

### 3. Batch Evaluation

Edit `scripts/eval.sh` with your model list and run:

```bash
bash scripts/eval.sh
```

### Key Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model_name_or_path` | Model path or HuggingFace ID | *required* |
| `--model_backbone` | Backend key from supported models list | *required* |
| `--dataset_config` | YAML config file path | *required* |
| `--data_basedir` | Base directory for data (config paths resolved here) | `./data/` |
| `--gpu_ids` | Comma-separated GPU IDs | `"0"` |
| `--dispatch_batch_size` | Samples per GPU dispatch | `500` |
| `--infer_batch_size` | Batch size per inference step | `1` |
| `--dtype` | Torch dtype | `bfloat16` |
| `--max_length` | Max sequence length | `32768` |
| `--tensor_parallel_size` | Tensor parallelism size | `1` |
| `--output_dir` | Results output directory | `outputs/` |

## Data Format

Datasets use JSONL format with multimodal query-candidate pairs:

```json
{
  "id": "sample_001",
  "instruction_query": "Find the document that matches this query.",
  "instruction_cand": "Represent this document for retrieval.",
  "query": [
    {"type": "text", "text": "Long text query..."},
    {"type": "image", "image": "path/to/query_img.jpg"}
  ],
  "candidates": [
    [{"type": "text", "text": "Candidate document 1..."}, {"type": "image", "image": "path/to/img1.jpg"}],
    [{"type": "text", "text": "Candidate document 2..."}]
  ],
  "metadata": {
    "candidate_ids": ["cand_0", "cand_1"],
    "ground_truth": "cand_0",
  }
}
```

## Output Structure

```
outputs/
└── <model_name>/
    └── <task_category>/
        └── <dataset_parser>/
            └── <dataset_name>/
                ├── qry.jsonl       # Query embeddings
                ├── cand.jsonl      # Candidate embeddings
                ├── metrics.json    # Evaluation metrics (Hit@k, NDCG, MRR, etc.)
                └── details.jsonl   # Per-sample prediction details
```

## Metrics

- **Hit@k**: Whether the correct candidate is in top-k predictions
- **NDCG**: Normalized Discounted Cumulative Gain
- **MRR**: Mean Reciprocal Rank
- **Precision/Recall**: Standard retrieval metrics

## Project Structure

```
MMLongEmbed/
├── mmlongembed/
│   ├── eval.py                      # Main evaluation entry point
│   └── src/
│       ├── arguments.py             # CLI argument definitions
│       ├── data/
│       │   ├── manager.py           # Dataset loading and preprocessing
│       │   ├── collator.py          # Multimodal batch collation
│       │   └── tasks/               # Task-specific dataset classes
│       ├── model/
│       │   ├── manager.py           # Multi-GPU inference orchestrator
│       │   └── backbone/            # Model-specific workers and embedders
│       ├── draw/                    # Visualization scripts
│       └── utils/
│           ├── evaluator.py         # Retrieval metric computation
│           ├── metrics.py           # Ranking metrics (NDCG, MRR, etc.)
│           ├── decorators.py        # Timer and error-handling utilities
│           └── plot.py              # Result plotting
├── configs/                         # Task configuration YAML files
├── data/
│   ├── instruction/                 # Dataset annotations
│   ├── images/                      # Image assets
│   └── video/                       # Video frame assets
├── scripts/
│   └── eval.sh                      # Batch evaluation launcher
└── outputs/                         # Experiment results
```
