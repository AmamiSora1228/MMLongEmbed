#!/bin/bash

# ================== 🔧 路径配置 ==================
# 基础路径（留空则使用默认值）
DATA_BASEDIR=""        # Default: "MMLongEmbed/data"
OUTPUT_BASEDIR=""      # Default: "MMLongEmbed/outputs"

# 🔥 配置路径列表（支持多个数据集评估）
CONFIG_PATHS=(
    "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/configs/documents/docs_ret.yaml"
    "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/configs/documents/docs_text_ret.yaml"
    "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/configs/documents/docs_sum.yaml"
)

# ================== ⚙️ 推理参数 ==================
GPU_IDS="0,2,1,3"
DISPATCH_BS=500
INFER_BS=2
TP_SIZE=2
DTYPE="bfloat16"
MAX_LEN=32768


MODELS=(
    "qwen3-2b:/storage/lcm_lab/sora/lab/embedding/model/Qwen3-VL-Embedding-2B:qwen3_vl"
    "qwen3-8b:/storage/lcm_lab/sora/lab/embedding/model/Qwen3-VL-Embedding-8B:qwen3_vl"
)


echo "🎯 Starting evaluation pipeline..."
echo "   Models: ${#MODELS[@]}"
echo "   Configs: ${#CONFIG_PATHS[@]}"
echo "   Total runs: $((${#MODELS[@]} * ${#CONFIG_PATHS[@]}))"
echo "========================================"

for model_entry in "${MODELS[@]}"; do
    IFS=':' read -r MODEL_KEY MODEL_PATH BACKBONE <<< "$model_entry"
    
    echo -e "\n\033[1;34m[Model: $MODEL_KEY]\033[0m"
    echo "   Path: $MODEL_PATH"
    
    if [ ! -d "$MODEL_PATH" ]; then
        echo "   ⚠️  Skip: Model path not found"
        continue
    fi


    for CONFIG_PATH in "${CONFIG_PATHS[@]}"; do
        CONFIG_NAME=$(basename "$CONFIG_PATH" .yaml)
        echo -e "\n   📋 Config: $CONFIG_NAME"
        echo "   Path: $CONFIG_PATH"
        
        if [ ! -f "$CONFIG_PATH" ]; then
            echo "   ⚠️  Skip: Config file not found"
            continue
        fi

        # 🔥 动态输出目录：按 model + config 隔离结果
        if [[ -n "$OUTPUT_BASEDIR" ]]; then
            RUN_OUTPUT_DIR="$OUTPUT_BASEDIR/$MODEL_KEY/$CONFIG_NAME"
            mkdir -p "$RUN_OUTPUT_DIR"
        else
            RUN_OUTPUT_DIR=""
        fi


        cmd=(
            mmlongembed.eval
            --model_name_or_path "$MODEL_PATH"
            --model_backbone "$BACKBONE"
            --gpu_ids "$GPU_IDS"
            --dispatch_batch_size "$DISPATCH_BS"
            --infer_batch_size "$INFER_BS"
            --tensor_parallel_size "$TP_SIZE"
            --dtype "$DTYPE"
            --max_length "$MAX_LEN"
            --dataset_config "$CONFIG_PATH"
        )


        [[ -n "$DATA_BASEDIR" ]] && cmd+=(--data_basedir "$DATA_BASEDIR")
        [[ -n "$RUN_OUTPUT_DIR" ]] && cmd+=(--output_dir "$RUN_OUTPUT_DIR")

        echo "   🚀 Running: ${cmd[*]}"
        "${cmd[@]}"
        
        if [ $? -eq 0 ]; then
            echo "   ✅ $MODEL_KEY + $CONFIG_NAME: Success"
        else
            echo "   ❌ $MODEL_KEY + $CONFIG_NAME: Failed"

        fi
    done
done

echo -e "\n========================================"
echo "🎉 Pipeline Finished!"
echo "========================================"