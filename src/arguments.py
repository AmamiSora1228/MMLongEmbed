from dataclasses import dataclass, field
from transformers import TrainingArguments
from typing import List

@dataclass
class DataArguments:
    dataset_config: str = field(default=None, metadata={"help": "Path to the YAML file containing dataset configurations."})
    data_basedir: str = field(default=None, metadata={"help": "Base directory prepended to all dataset paths."})
    output_dir: str = field(default="./exps", metadata={"help": "Directory where embedding JSONL results will be stored."})
    image_decay_factor: float = field(default=None, metadata={"help": "Resolution decay factor for multi-image/video inputs."})
    max_len: int = field(default=32768, metadata={"help": "Maximum sequence length for tokenization."})
    model_backbone: str = field(default="qwen2_vl", metadata={"help": "Architecture type (e.g., qwen2_vl, llava)."})
    image_resolution: str = field(default=None, metadata={"help": "for models i.e. LLaVA-next and Qwen, resize images first, none means using original image resolution. This is only works when `--resize_use_processor false`."})

@dataclass
class ModelArguments:
    model_name: str = field(metadata={"help": "The exact model path or HF hub ID used by vLLM."})
    gpu_ids: str = field(default="0,1,2,3,4,5,6,7", metadata={"help": "Comma-separated list of CUDA device IDs."})
    port: int = field(default=8006, metadata={"help": "The starting port for the vLLM server cluster."})
    concurrency_per_gpu: int = field(default=1, metadata={"help": "Number of concurrent requests handled by each GPU."})
    log_dir: str = field(default="./logs", metadata={"help": "Directory for stdout/stderr logs from vLLM workers."})

@dataclass
class vLLMDeployArguments:
    runner: str = field(default="pooling", metadata={"help": "Task runner type. Use 'pooling' for embeddings/reward models."})
    max_model_len: int = field(default=32768, metadata={"help": "Maximum model context length. Adjusted for VRAM safety."})
    dtype: str = field(default="bfloat16", metadata={"help": "Data type for model weights and activations."})
    max_num_seqs: int = field(default=16, metadata={"help": "Maximum number of sequences per iteration."})
    gpu_memory_utilization: float = field(default=0.90, metadata={"help": "Fraction of GPU memory to use for the vLLM engine."})
    trust_remote_code: bool = field(default=True, metadata={"help": "Whether to trust remote code from huggingface."})


@dataclass
class GenerationArguments:
    temperature: float = field(default=0.0, metadata={"help": "Inference temperature (client-side only)."})
    top_p: float = field(default=1.0, metadata={"help": "Cumulative probability for top-p sampling."})
    max_tokens: int = field(default=2000, metadata={"help": "Maximum tokens to generate (not applicable for embeddings)."})