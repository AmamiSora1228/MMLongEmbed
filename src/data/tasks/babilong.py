import os
import sys

from datasets import load_dataset
from longvlm2vec.src.data.tasks.base_eval_dataset import AutoEvalPairDataset, add_metainfo_hook


from soratools.utils import *
DATASET_PARSER_NAME = "babilong"
@AutoEvalPairDataset.register(DATASET_PARSER_NAME)
def load_image_cls_dataset( *args, **kwargs):
    dataset_name = kwargs["dataset_name"]
    file_name = kwargs["file_name"]
    dataset = read_jsonl(f"/storage/lcm_lab/sora/lab/embedding/longvlm2vec/data/vlm2vec_eval/{file_name}/{dataset_name}.jsonl")
    return dataset, None
