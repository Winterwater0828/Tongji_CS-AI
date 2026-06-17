"""
数据集准备脚本
将 Paint4Poem 和 HumanArt 整理为训练格式
"""
import pandas as pd
import os
import json
import shutil
import zipfile as zf
from pathlib import Path

# ============================================
# 1. 整理 Paint4Poem 数据集
# ============================================
csv_path = "Paint4Poem/Paint4Poem-Zikai-poem-subset/POEM-IMAGE.csv"
images_dir = "Paint4Poem/Paint4Poem-Zikai-poem-subset/images"
output_dir = "training_data/paint4poem"
os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv(csv_path)

# 准备 metadata.jsonl（diffusers 训练格式）
metadata_lines = []
for idx, row in df.iterrows():
    image_id = row['ImageID']  # e.g., Gushici-0
    caption = row['ImageCaption']  # e.g., "山有木兮木有枝 心悦君兮君不知"

    # 查找对应的图片文件（可能是 .PNG 或 .jpg）
    for ext in ['.PNG', '.jpg', '.png', '.JPG']:
        src = os.path.join(images_dir, f"{image_id}{ext}")
        if os.path.exists(src):
            # 复制图片到训练目录
            dst = os.path.join(output_dir, f"{image_id}{ext}")
            shutil.copy2(src, dst)

            # 构建水墨画风格 prompt
            prompt = f"Chinese ink wash painting style, {caption}, traditional ink brush painting, shuimo, minimalist, elegant, black and white, poetic atmosphere"
            metadata_lines.append({
                "file_name": f"{image_id}{ext}",
                "text": prompt
            })
            break

# 写入 metadata.jsonl
with open(os.path.join(output_dir, "metadata.jsonl"), "w", encoding="utf-8") as f:
    for line in metadata_lines:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")

print(f"[OK] Paint4Poem: {len(metadata_lines)} training samples -> {output_dir}")

# ============================================
# 2. 整理 HumanArt 数据集（水墨画相关风格）
# ============================================
# HumanArt 有 cartoon, sketch, digital_art, kids_drawing 四个子集
# 这些都可以帮助模型学习非写实风格

humanart_styles = ["cartoon", "sketch", "digital_art", "kids_drawing"]
humanart_output = "training_data/humanart"
os.makedirs(humanart_output, exist_ok=True)

h_metadata = []

for style in humanart_styles:
    json_file = f"humanart/training_humanart_{style}.json"
    zip_file = f"humanart/{style}.zip"

    if not os.path.exists(json_file):
        print(f"[WARN] 跳过 {style}: 找不到 {json_file}")
        continue

    # HumanArt 使用 COCO 格式: {"images": [...], "annotations": [...], "categories": [...]}
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 从 "images" 字段获取图片列表
    images_list = data.get("images", [])
    if not images_list and isinstance(data, list):
        images_list = data

    if os.path.exists(zip_file):
        extract_dir = os.path.join(humanart_output)
        if not os.path.exists(os.path.join(extract_dir, style)):
            print(f"   [PKG] 解压 {zip_file} → {extract_dir}/{style}/")
            with zf.ZipFile(zip_file, "r") as z:
                z.extractall(humanart_output)

    for item in images_list[:50]:  # 每个风格取50张
        img_rel_path = item.get("file_name", "")  # JSON: "HumanArt/images/.../cartoon/xxx.jpg"

        # 从 JSON 路径中提取文件名
        img_basename = os.path.basename(img_rel_path)

        # 解压后实际路径: training_data/humanart/{style}/{basename}
        actual_path = os.path.join(humanart_output, style, img_basename)

        # 也尝试 JSON 中的完整路径
        json_full_path = os.path.join(humanart_output, img_rel_path)

        caption = item.get("description", f"{style} style artwork")

        if os.path.exists(actual_path):
            h_metadata.append({
                "file_name": os.path.join(style, img_basename),
                "text": f"artistic {style} style, {caption}, non-photorealistic, stylized artwork"
            })
        elif os.path.exists(json_full_path):
            h_metadata.append({
                "file_name": img_rel_path,
                "text": f"artistic {style} style, {caption}, non-photorealistic, stylized artwork"
            })
        else:
            # 图片还没解压或路径不匹配，跳过
            pass

print(f"[OK] HumanArt: {len(h_metadata)} 条辅助训练数据")
print(f"\n[PKG] 数据集准备完成！")
print(f"   Paint4Poem: training_data/paint4poem/ ({len(metadata_lines)} images)")
print(f"   HumanArt:   training_data/humanart/ ({len(h_metadata)} images)")
print(f"\n下一步: 将 training_data/ 文件夹上传到云服务器")
