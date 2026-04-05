import os
import sys

from datasets import load_dataset
from mmlongembed.src.data.tasks.base_eval_dataset import AutoEvalPairDataset, add_metainfo_hook
from soratools.utils import *

DATASET_PARSER_NAME = "sharegpt"

def _prepend_root_path(image_data, root_path):
    if isinstance(image_data, str):
        return os.path.join(root_path, image_data)
    elif isinstance(image_data, list):
        return [_prepend_root_path(item, root_path) for item in image_data]
    
    return image_data

@AutoEvalPairDataset.register(DATASET_PARSER_NAME)
def load_image_cls_dataset(*args, **kwargs):
    image_root = kwargs.get('image_root', '')
    data_path = kwargs.get('data_path', '')
    dataset = read_jsonl(data_path)
    for item in dataset:
        for img_field in ["image", "query_image", "cand_image"]:
            if img_field in item and item[img_field] is not None:
                item[img_field] = _prepend_root_path(item[img_field], image_root)
    return dataset, None