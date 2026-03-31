import os
import sys

from datasets import load_dataset
from longvlm2vec.src.data.tasks.base_eval_dataset import AutoEvalPairDataset, add_metainfo_hook


@add_metainfo_hook
def data_prepare(batch_dict, *args, **kwargs):
    image_root = kwargs['image_root']
    query_texts, query_images, cand_texts, cand_images, dataset_infos = [], [], [], [], []
    
    qry_insts = []
    
    for qry_inst, qry_text, qry_img_path, tgt_texts in (
            zip(batch_dict['qry_inst'], batch_dict['qry_text'], batch_dict['qry_img_path'], batch_dict['tgt_text'])):
        
        qry_inst_clean = qry_inst.replace("<|image_1|>", "") if qry_inst else ""
        # to stay consistent with v1 eval
        qry_text = qry_text.replace(" \n", "\n") + "\n" if qry_text else "\n"
        
        qry_insts.append(qry_inst_clean)
        query_texts.append([qry_text])  # 保持为列表
        
        # 修复：确保 tgt_texts 是列表
        if isinstance(tgt_texts, str):
            tgt_texts = [tgt_texts]
        elif not isinstance(tgt_texts, list):
            tgt_texts = list(tgt_texts) if tgt_texts else []
            
        qry_img_path = os.path.join(image_root, qry_img_path) if qry_img_path else None
        query_images.append([{"bytes": [None], "paths": [qry_img_path]}])
        cand_texts.append(tgt_texts)
        cand_images.append([None] * len(tgt_texts))
        dataset_infos.append({
            "cand_names": tgt_texts,
            "label_name": tgt_texts[0] if tgt_texts else "",
        })

    return {
        "qry_inst": qry_insts, 
        "query_text": query_texts, 
        "query_image": query_images,
        "cand_text": cand_texts, 
        "cand_image": cand_images,
        "dataset_infos": dataset_infos
    }




DATASET_PARSER_NAME = "image_cls"
DATASET_HF_PATH = "ziyjiang/MMEB_Test_Instruct"
@AutoEvalPairDataset.register(DATASET_PARSER_NAME)
def load_image_cls_dataset( *args, **kwargs):
    dataset_name = kwargs["dataset_name"]
    dataset = load_dataset(DATASET_HF_PATH, dataset_name, split="test")
    num_sample_per_subset = kwargs.get("num_sample_per_subset", sys.maxsize)
    if num_sample_per_subset is not None and type(num_sample_per_subset) is str and num_sample_per_subset.isdigit():
        num_sample_per_subset = int(num_sample_per_subset)
    if num_sample_per_subset < dataset.num_rows:
        dataset = dataset.select(range(num_sample_per_subset))
        print(f"Subsample to {len(dataset)} samples")
    dataset = dataset.map(lambda x: data_prepare(x, **kwargs), batched=True,
                          batch_size=1, num_proc=1,
                          drop_last_batch=False, load_from_cache_file=False)
    dataset = dataset.select_columns(["query_text", "query_image", "cand_text", "cand_image", "dataset_infos"])
    return dataset, None
