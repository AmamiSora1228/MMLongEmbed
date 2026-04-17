import os
import json
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ================= 配置区 =================
# 你的基础路径
BASE_DIR = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/Qwen3-VL-Embedding-2B/docs_ret"
# 提取的指标名称
METRIC_KEY = "hit@1" 
# ==========================================

def generate_heatmap():
    # 定义预期的坐标轴刻度顺序，保证画图时不会乱序
    depths = [f"d{i}" for i in range(0, 110, 10)]
    lengths = ["1k", "2k", "4k", "8k", "16k", "32k"]
    
    data = []
    
    # 遍历所有深度和长度组合
    for d in depths:
        for l in lengths:
            file_path = os.path.join(BASE_DIR, d, l, "metrics.json")
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        metrics = json.load(f)
                        # 提取具体的指标值并转为浮点数
                        val = float(metrics.get(METRIC_KEY, 0.0))
                        data.append({"Depth": d, "Length": l, "Score": val})
                except Exception as e:
                    print(f"读取或解析文件失败 {file_path}: {e}")
            else:
                # 如果某个长度或深度的文件还没跑出来，填入 NaN 或 0
                data.append({"Depth": d, "Length": l, "Score": None})
                print(f"警告: 找不到文件 {file_path}")

    # 转化为 DataFrame
    df = pd.DataFrame(data)
    
    if df.empty:
        print("没有读取到任何有效数据，请检查基础路径！")
        return

    # 透视为热力图所需的二维矩阵，行是深度，列是长度
    pivot_df = df.pivot(index="Depth", columns="Length", values="Score")
    
    # 强制按照我们定义的顺序排列轴
    pivot_df = pivot_df.reindex(index=depths, columns=lengths)
    
    # 开始绘图
    plt.figure(figsize=(10, 8))
    
    # 使用 seaborn 画热力图，cmap="RdYlGn" 代表 红-黄-绿 渐变（表现越好越绿）
    sns.heatmap(
        pivot_df, 
        annot=True,         # 显示具体数字
        fmt=".1f",          # 保留一位小数
        cmap="RdYlGn",      # 颜色映射
        cbar_kws={'label': f'{METRIC_KEY} (%)'},
        vmin=0,             # 最小值锁定到0
        vmax=100            # 最大值锁定到100
    )
    
    plt.title(f"Needle In A Haystack - {METRIC_KEY.upper()}", fontsize=14, pad=15)
    plt.xlabel("Context Length", fontsize=12)
    plt.ylabel("Document Depth", fontsize=12)
    plt.tight_layout()
    
    # 保存图片
    output_img = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/utils/task/niah/niah_heatmap.png"
    plt.savefig(output_img, dpi=300)
    print(f"\n🎉 绘图成功！图片已保存至当前目录下的: {output_img}")

if __name__ == "__main__":
    generate_heatmap()