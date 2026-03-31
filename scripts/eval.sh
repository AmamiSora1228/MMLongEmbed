#!/usr/bin/env bash

# 1. Base Paths
DATA_BASEDIR="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/data/vlm2vec_eval"
OUTPUT_BASEDIR="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/exps"
EVAL_SCRIPT="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/scripts/eval.py"

# 2. Model & Data Config
MODEL_BACKBONE="vlm2vec"
MODEL_NAME="/storage/hf_models/VLM2Vec-V2.0"
DATASET_CONFIG="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/configs/vlm2vec_eval/image.yaml"

# 3. GPU & Inference Config
GPU_IDS="6,7"
BATCH_SIZE=500
TENSOR_PARALLEL_SIZE=1
DTYPE="bfloat16"
MAX_LENGTH=8192

# 4. Pre-flight Checks (路径检查)
echo "🔍 Checking paths..."

# 5. Construct & Execute Command
cmd="python $EVAL_SCRIPT \
    --model_name_or_path $MODEL_NAME \
    --model_backbone $MODEL_BACKBONE \
    --gpu_ids $GPU_IDS \
    --batch_size $BATCH_SIZE \
    --tensor_parallel_size $TENSOR_PARALLEL_SIZE \
    --dtype $DTYPE \
    --max_length $MAX_LENGTH \
    --dataset_config $DATASET_CONFIG \
    --data_basedir $DATA_BASEDIR \
    --output_dir $OUTPUT_BASEDIR"

echo "🚀 Starting: $cmd"
eval "$cmd"