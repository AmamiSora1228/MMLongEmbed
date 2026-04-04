#!/usr/bin/env bash

# Base Paths
DATA_BASEDIR="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/data/vlm2vec_eval"
EVAL_SCRIPT="/storage/lcm_lab/sora/lab/embedding/longvlm2vec/scripts/eval.py"

# GPU & Inference Config
GPU_IDS="0,1,2,3,4,5,6,7"
BATCH_SIZE=100
TENSOR_PARALLEL_SIZE=8
DTYPE="bfloat16"
MAX_LENGTH=32768

# 模型列表
declare -a MODELS=(
    "qwen3_vl_2b:/storage/lcm_lab/sora/lab/embedding/model/Qwen3-VL-Embedding-2B:qwen3_vl"
    "qwen3_vl_8b:/storage/lcm_lab/sora/lab/embedding/model/Qwen3-VL-Embedding-8B:qwen3_vl"
)

# 定义三个任务配置：任务标识、输出基目录、数据集配置文件
declare -a TASKS=(
    "default:/storage/lcm_lab/sora/lab/embedding/longvlm2vec/exps/exps:/storage/lcm_lab/sora/lab/embedding/longvlm2vec/configs/vlm2vec_eval/image.yaml"
    "q:/storage/lcm_lab/sora/lab/embedding/longvlm2vec/exps/exps_q:/storage/lcm_lab/sora/lab/embedding/longvlm2vec/configs/vlm2vec_eval/image_q.yaml"
    "p:/storage/lcm_lab/sora/lab/embedding/longvlm2vec/exps/exps_p:/storage/lcm_lab/sora/lab/embedding/longvlm2vec/configs/vlm2vec_eval/image_p.yaml"
)

echo "🎯 将依次运行 ${#MODELS[@]} 个模型 × ${#TASKS[@]} 个任务"
echo "========================================"

# 遍历每个模型
for model_info in "${MODELS[@]}"; do
    IFS=':' read -r model_key model_path model_backbone <<< "$model_info"
    
    # 检查模型路径
    if [ ! -d "$model_path" ]; then
        echo "⚠️  跳过: 模型路径不存在 $model_path"
        continue
    fi
    
    # 遍历每个任务配置
    for task_info in "${TASKS[@]}"; do
        IFS=':' read -r task_suffix task_output_base task_dataset_config <<< "$task_info"
        
        echo ""
        echo "========================================"
        echo "🚀 运行: 模型=$model_key | 任务=$task_suffix"
        echo "📂 输出基目录: $task_output_base"
        echo "📄 数据集配置: $task_dataset_config"
        echo "========================================"
        
        # 为当前模型在当前任务下创建输出目录
        MODEL_OUTPUT_DIR="${task_output_base}/${model_key}"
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
            --dataset_config $task_dataset_config \
            --data_basedir $DATA_BASEDIR \
            --output_dir $MODEL_OUTPUT_DIR"
        
        echo "执行命令: $cmd"
        eval "$cmd"
        
        if [ $? -eq 0 ]; then
            echo "✅ 完成: ${model_key} 任务 ${task_suffix}"
        else
            echo "❌ 失败: ${model_key} 任务 ${task_suffix}"
        fi
        
        # 清理GPU缓存
        echo "🧹 清理GPU缓存..."
        python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
        echo "⏳ 等待3秒..."
        sleep 3
    done
done

echo ""
echo "========================================"
echo "🎉 所有模型 × 所有任务运行完成"
echo "========================================"