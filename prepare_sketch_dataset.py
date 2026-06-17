"""
准备 HumanArt Sketch 数据集 - 用于实验要求(3)：其他数据集微调生成写实画/素描画
"""
import os, json, shutil

# 源文件和目标
src_dir = "training_data/humanart/sketch"
dst_dir = "training_data_sketch/sketch"
os.makedirs(dst_dir, exist_ok=True)

# 只取前50张，快速训练
images = [f for f in os.listdir(src_dir) if f.endswith(('.jpg', '.png', '.PNG', '.JPG'))]

metadata = []
for img in images[:50]:
    # 复制图片
    shutil.copy2(os.path.join(src_dir, img), os.path.join(dst_dir, img))
    # 素描风格 prompt（写实/素描风格，和水墨画形成对比）
    prompt = "pencil sketch style, black and white line drawing, hand drawn sketch, artistic, detailed, monochrome"
    metadata.append({"file_name": img, "text": prompt})

# 写入 metadata.jsonl
with open(os.path.join(dst_dir, "metadata.jsonl"), "w", encoding="utf-8") as f:
    for item in metadata:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"Done: {len(metadata)} sketch images -> {dst_dir}")
print(f"Next: pack and upload training_data_sketch/")
