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
    image_resolution: str = field(default=None, metadata={"help": "for models i.e. LLaVA-next and Qwen, resize images first, none means using original image resolution. This is only works when `--resize_use_processor false`."})

@dataclass
class ModelArguments:
    model_name_or_path: str = field(metadata={"help": "The exact model path or HF hub ID used by vLLM."})
    gpu_ids: str = field(default="0,1,2,3,4,5,6,7", metadata={"help": "Comma-separated list of CUDA device IDs."})
    concurrency_per_gpu: int = field(default=1, metadata={"help": "Number of concurrent requests handled by each GPU."})
    max_len: int = field(default=128000, metadata={"help": "Maximum model context length. Adjusted for VRAM safety."})
    dtype: str = field(default="bfloat16", metadata={"help": "Data type for model weights and activations."})
    model_backbone: str = field(default="qwen2_vl", metadata={"help": "Architecture type (e.g., qwen2_vl, llava)."})
    tensor_parallel_size: int = field(default=1, metadata={"help": "Number of GPUs per model instance (tensor parallel size). Total workers = num_gpus // tensor_parallel_size."})

