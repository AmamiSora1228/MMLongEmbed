#!/usr/bin/env bash

# Base Paths
DATA_BASEDIR="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/data/vlm2vec_eval"
OUTPUT_BASEDIR="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/exps"
EVAL_SCRIPT="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/scripts/eval.py"

OUTPUT_BASEDIR="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/exps"
DATASET_CONFIG="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/configs/vlm2vec_eval/image.yaml" 


# GPU & Inference Config
GPU_IDS="1,2,3,4,5,6,7,8"
BATCH_SIZE=100
TENSOR_PARALLEL_SIZE=8
DTYPE="bfloat16"
MAX_LENGTH=32768

declare -a MODELS=(
    "mllama:/storage/lcm_lab/sora/lab/embedding/model/mmE5-mllama-11b-instruct:llama_v"

)

echo "🎯 将依次运行 ${#MODELS[@]} 个模型"
echo "========================================"

# 遍历运行每个模型
for model_info in "${MODELS[@]}"; do
    IFS=':' read -r model_key model_path model_backbone <<< "$model_info"
    
    echo ""
    echo "========================================"
    echo "🚀 开始运行: $model_key"
    echo "📍 路径: $model_path"
    echo "🔧 Backbone: $model_backbone"
    echo "========================================"
    
    # 检查路径
    if [ ! -d "$model_path" ]; then
        echo "⚠️  跳过: 模型路径不存在 $model_path"
        continue
    fi
    
    # 选择数据集配置
    DATASET_CONFIG="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/configs/vlm2vec_eval/image.yaml"
    # 创建输出目录
    MODEL_OUTPUT_DIR=$OUTPUT_BASEDIR
    mkdir -p "$MODEL_OUTPUT_DIR"
    
    # 构建命令
    cmd="python $EVAL_SCRIPT \
        --model_name_or_path $model_path \
        --model_backbone $model_backbone \
        --gpu_ids $GPU_IDS \
        --batch_size $BATCH_SIZE \
        --tensor_parallel_size $TENSOR_PARALLEL_SIZE \
        --dtype $DTYPE \
        --max_length $MAX_LENGTH \
        --dataset_config $DATASET_CONFIG \
        --data_basedir $DATA_BASEDIR \
        --output_dir $MODEL_OUTPUT_DIR"
    
    # 执行
    echo "执行命令..."
    eval "$cmd"
    
    if [ $? -eq 0 ]; then
        echo "✅ $model_key 完成"
    else
        echo "❌ $model_key 失败，继续下一个"
    fi
    
    # 可选：清理GPU缓存
    echo "🧹 清理GPU缓存..."
    python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
    
    echo "⏳ 等待5秒..."
    sleep 5
done

echo ""
echo "========================================"
echo "🎉 所有模型运行完成"
echo "========================================"