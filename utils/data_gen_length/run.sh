#!/bin/bash
# run_auto_batch.sh - 纯 CPU 极速分桶（输入 List 配置 + 输出自动推导）

# 🔧 ================= 全局配置（按需修改） =================
: "${MODEL_PATH:=/storage/lcm_lab/sora/lab/embedding/model/Qwen3-VL-Embedding-2B}"
: "${DATA_PATH:=/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/images}"
: "${NUM_WORKERS:=10}"
: "${OUTPUT_SUFFIX:=_binned}"  # 输出文件名自动追加的后缀（如 test.jsonl → test_binned.jsonl）

BASE_SCRIPT="/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/utils/data_gen_length/run.py"
# =========================================================

# 🔑 你唯一需要修改的地方：输入文件列表（每行一个完整路径）
INPUT_FILES=(
    "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/length/niah_question.jsonl"
)

echo "🖥️  纯 CPU 极速分桶模式启动"
echo "📊 待处理文件数: ${#INPUT_FILES[@]}"
echo "🧵 Workers: $NUM_WORKERS"
echo "📝 输出规则: 同目录 + 自动追加 '${OUTPUT_SUFFIX}.jsonl'"
echo "=========================================================="

SUCCESS_COUNT=0
SKIP_FAIL_COUNT=0

for INPUT_FILE in "${INPUT_FILES[@]}"; do
    # 🔄 自动推导输出路径（保持原目录，仅改文件名后缀）
    OUTPUT_FILE="${INPUT_FILE%.jsonl}${OUTPUT_SUFFIX}.jsonl"
    
    echo ""
    echo "📦 处理: $(basename "$(dirname "$INPUT_FILE")")/$(basename "$INPUT_FILE")"
    echo "🔍 输入: $INPUT_FILE"
    echo "📤 输出: $OUTPUT_FILE"
    
    # 检查输入文件
    if [ ! -f "$INPUT_FILE" ]; then
        echo "⚠️  输入文件不存在，跳过！"
        ((SKIP_FAIL_COUNT++))
        continue
    fi
    
    # 🔹 构建执行命令
    CMD=(
        python3 "$BASE_SCRIPT"
        --model "$MODEL_PATH"
        --input "$INPUT_FILE"
        --output "$OUTPUT_FILE"
        --data-path "$DATA_PATH"
        --num-workers "$NUM_WORKERS"
    )
    
    echo "🚀 执行: ${CMD[*]}"
    echo "----------------------------------------------------------"
    
    # 执行并捕获状态
    START_TIME=$(date +%s)
    if "${CMD[@]}"; then
        END_TIME=$(date +%s)
        echo "✅ 处理成功！耗时: $((END_TIME - START_TIME))秒"
        ((SUCCESS_COUNT++))
        
        # 自动列出该目录下生成的分桶文件
        echo "📁 生成分桶文件:"
        ls -lh "${INPUT_FILE%.jsonl}${OUTPUT_SUFFIX}"_*.jsonl 2>/dev/null | awk '{print "   • "$NF" ("$5")"}' || echo "   (无)"
    else
        echo "❌ 处理失败！请检查上方 Python 报错"
        ((SKIP_FAIL_COUNT++))
    fi
    echo "=========================================================="
done

# 📊 最终汇总
echo ""
echo "🏁 批量任务完成！"
echo "📊 成功: ${SUCCESS_COUNT} | 跳过/失败: ${SKIP_FAIL_COUNT}"
echo "📁 输出文件已保存在各自输入文件的同级目录下"