
import json
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[4]
from mmlongembed.src.data.tasks.base_eval_dataset import AutoEvalPairDataset

# Resolve project root (4 levels up from this file)
PROJECT_ROOT = Path(__file__).resolve().parents[4]

def _prepend_root(img_data, root: Path):
    """
    Recursively attach root path to image filenames.
    Works for single strings or lists of paths.
    """
    if isinstance(img_data, list):
        return [_prepend_root(i, root) for i in img_data]
    return str(root / img_data) if isinstance(img_data, str) else img_data

@AutoEvalPairDataset.register("image_cls")
def load_image_cls_dataset(**kwargs):
    # 1. Setup paths (Using Path objects for cleaner joining)
    dataset_name = kwargs["dataset_name"]
    image_root = Path(kwargs["data_basedir"]) / kwargs.get("image_dir", "")
    anno_file = Path(kwargs["data_basedir"]) / kwargs["anno_dir"] / f"{dataset_name}.jsonl" 

    # 2. Load JSONL data
    with open(anno_file, 'r', encoding='utf-8') as f:
        dataset = [json.loads(line) for line in f]

    # 3. Inject absolute paths into image fields
    for item in dataset:
        for field in ["query_image", "cand_image"]:
            if item.get(field):
                item[field] = _prepend_root(item[field], image_root)

    # 4. Handle subsampling
    limit = kwargs.get("num_sample_per_subset")
    if limit and str(limit).isdigit():
        limit = int(limit)
        if limit < len(dataset):
            dataset = dataset[:limit]
            print(f">>> Subsampled dataset to {len(dataset)} samples")

    return dataset, None