"""
用古诗原文作 Prompt 的数据集准备
训练后可直接输入诗句生成水墨画，无需画面描述
"""
import os, json, shutil, pandas as pd

csv_path = "Paint4Poem/Paint4Poem-Zikai-poem-subset/POEM-IMAGE.csv"
images_dir = "Paint4Poem/Paint4Poem-Zikai-poem-subset/images"
output_dir = "training_data_poem_150/poem"
os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv(csv_path)

# 取前150张
df = df.head(150)

metadata = []
for _, row in df.iterrows():
    image_id = row['ImageID']
    # 用画题中的核心诗句作为 Prompt（纯诗句，不加英文描述）
    poem_key = row['ImageCaption']  # "山有木兮木有枝 心悦君兮君不知"

    # 找对应图片
    for ext in ['.PNG', '.jpg', '.png', '.JPG']:
        src = os.path.join(images_dir, f"{image_id}{ext}")
        if os.path.exists(src):
            dst = os.path.join(output_dir, f"{image_id}{ext}")
            shutil.copy2(src, dst)

            # Prompt：只用中文诗句 + 风格词（让LoRA学会诗句→水墨画的映射）
            prompt = f"ink wash painting, Chinese poem: {poem_key}, traditional shuimo style"
            metadata.append({"file_name": f"{image_id}{ext}", "text": prompt})
            break

# 写入 metadata.jsonl
with open(os.path.join(output_dir, "metadata.jsonl"), "w", encoding="utf-8") as f:
    for item in metadata:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"[OK] {len(metadata)} poem-caption pairs -> {output_dir}")
print(f"Prompt format: ink wash painting, Chinese poem: {{诗句}}, traditional shuimo style")
print(f"Next: upload training_data_poem/ to cloud and run train_lora_poem.py")
