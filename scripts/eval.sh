#!/usr/bin/env bash

# 1. Base Paths
DATA_BASEDIR="/nvme1/sora/lab/embedding/longvlm2vec/data/vlm2vec_eval"
OUTPUT_BASEDIR="/nvme1/sora/lab/embedding/longvlm2vec/exps"

# 2. Model & Data Config
MODEL_BACKBONE="qwen2_vl"
MODEL_NAME="/nvme1/hf_models/Qwen2.5-VL-3B-Instruct"
DATASET_CONFIG="/nvme1/sora/lab/embedding/longvlm2vec/configs/vlm2vec_eval/image.yaml"

# 3. Construct command (Pay attention to the backslashes '\')
cmd="python /nvme1/sora/lab/embedding/longvlm2vec/scripts/eval.py \
    --gpu_ids 1 \
    --concurrency_per_gpu 50 \
    --model_backbone $MODEL_BACKBONE \
    --model_name_or_payj $MODEL_NAME \
    --dataset_config $DATASET_CONFIG \
    --data_basedir $DATA_BASEDIR \
    --output_dir $OUTPUT_BASEDIR"

# 4. Execute
echo "🚀 Starting Evaluation: $cmd"
eval "$cmd"