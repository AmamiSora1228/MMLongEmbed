import os
import json
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 基础配置
base_dir = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/Qwen3-VL-Embedding-2B"
contexts = ["1k", "2k", "4k", "8k", "16k", "32k"]
folders = [f"longdocurl_{c}" for c in contexts]

valid_contexts = []
hit1_scores = []

# 2. 读取数据
print("正在读取数据...")
for ctx, folder in zip(contexts, folders):
    filepath = os.path.join(base_dir, folder, "metrics.json")
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # JSON 中的值是字符串 "65.361"，需要转成 float
            hit1_val = float(data.get("hit@1", 0))
            hit1_scores.append(hit1_val)
            valid_contexts.append(ctx)
            print(f"[{ctx}] hit@1: {hit1_val}")
    else:
        print(f"⚠️ 警告: 找不到文件 {filepath}")
# 3. 开始绘制高颜值折线图
if not hit1_scores:
    print("未找到任何数据，请检查路径！")
else:
    # 设置图表风格 (Seaborn 白色网格风格，看起来更专业、现代)
    sns.set_theme(style="whitegrid", font_scale=1.2)
    plt.figure(figsize=(10, 6), dpi=300)

    # 画折线图：使用深蓝色，加粗线条，添加圆形数据点标记
    print(hit1_scores)
    print(valid_contexts)
    plt.plot(valid_contexts, hit1_scores, 
             marker='o', markersize=10, linewidth=3.5, 
             color='#2878b5', markeredgecolor='white', markeredgewidth=2,
             label='Hit@1 Score')

    # 在每个数据点上方添加具体的数值标签
    for i, score in enumerate(hit1_scores):
        plt.text(i, score + 0.5, f"{score:.2f}", 
                 ha='center', va='bottom', 
                 fontsize=11, fontweight='bold', color='#333333')

    # 标题和坐标轴标签
    plt.title("Hit@1 Trend across Document Lengths", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Context Length", fontsize=14, fontweight='bold', labelpad=10)
    plt.ylabel("Hit@1 Score (%)", fontsize=14, fontweight='bold', labelpad=10)

    # 动态调整 Y 轴范围，让图表上下留出一定空间，不至于贴边
    ymin = max(0, min(hit1_scores) - 5)
    ymax = min(100, max(hit1_scores) + 5)
    plt.ylim(ymin, ymax)

    # 优化网格线
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.grid(axis='x', visible=False) # 去掉 X 轴的竖向网格，画面更干净

    # 移除顶部和右侧的边框线
    sns.despine()

    # 保存图片
    output_img = os.path.join(base_dir, "hit1_trend_chart.png")
    plt.tight_layout()
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n🎉 绘图成功！图片已保存至: {output_img}")