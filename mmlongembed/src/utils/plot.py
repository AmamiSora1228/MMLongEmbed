import os
import json
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Basic config
base_dir = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/outputs/Qwen3-VL-Embedding-2B"
contexts = ["1k", "2k", "4k", "8k", "16k", "32k"]
folders = [f"longdocurl_{c}" for c in contexts]

valid_contexts = []
hit1_scores = []

# 2. Read data
print("Reading data...")
for ctx, folder in zip(contexts, folders):
    filepath = os.path.join(base_dir, folder, "metrics.json")
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # JSON values are strings like "65.361", convert to float
            hit1_val = float(data.get("hit@1", 0))
            hit1_scores.append(hit1_val)
            valid_contexts.append(ctx)
            print(f"[{ctx}] hit@1: {hit1_val}")
    else:
        print(f"⚠️ Warning: file not found {filepath}")
# 3. Draw line chart
if not hit1_scores:
    print("No data found, please check the path!")
else:
    # Seaborn whitegrid style for a professional, modern look
    sns.set_theme(style="whitegrid", font_scale=1.2)
    plt.figure(figsize=(10, 6), dpi=300)

    # Draw line chart: dark blue, bold line, circular markers
    print(hit1_scores)
    print(valid_contexts)
    plt.plot(valid_contexts, hit1_scores, 
             marker='o', markersize=10, linewidth=3.5, 
             color='#2878b5', markeredgecolor='white', markeredgewidth=2,
             label='Hit@1 Score')

    # Add value labels above each data point
    for i, score in enumerate(hit1_scores):
        plt.text(i, score + 0.5, f"{score:.2f}", 
                 ha='center', va='bottom', 
                 fontsize=11, fontweight='bold', color='#333333')

    # Title and axis labels
    plt.title("Hit@1 Trend across Document Lengths", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Context Length", fontsize=14, fontweight='bold', labelpad=10)
    plt.ylabel("Hit@1 Score (%)", fontsize=14, fontweight='bold', labelpad=10)

    # Dynamically adjust Y range to leave some breathing room
    ymin = max(0, min(hit1_scores) - 5)
    ymax = min(100, max(hit1_scores) + 5)
    plt.ylim(ymin, ymax)

    # Clean up grid: horizontal dashed only, no vertical grid
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.grid(axis='x', visible=False)

    # Remove top and right spines for a cleaner look
    sns.despine()

    # Save figure
    output_img = os.path.join(base_dir, "hit1_trend_chart.png")
    plt.tight_layout()
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n🎉 Chart saved successfully: {output_img}")