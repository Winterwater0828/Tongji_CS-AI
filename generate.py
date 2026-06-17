"""
古诗转水墨画 - CPU 版本
"""

from optimum.intel.openvino import OVStableDiffusionPipeline
import torch
import os
from datetime import datetime

# ========== CPU 优化配置 ==========
os.environ["OMP_NUM_THREADS"] = "4"
torch.set_num_threads(4)

print("=" * 60)
print("古诗转水墨画 - 文生图实验（本地实现文生图流程）")
print(f"PyTorch 版本: {torch.__version__}")
print("=" * 60)

# ========== 加载模型 ==========
print("\n加载模型...")
model_path = "models/dreamshaper-8-lcm-openvino"
#sd-v1-5-int8-ov
#models/dreamshaper-8-lcm-openvino
pipe = OVStableDiffusionPipeline.from_pretrained(
    model_path,
    device="CPU"
)
print("模型加载完成")

# ========== 古诗提示词（水墨画风格） ==========
prompt = """
'Beautiful fruits in trees'
"""

negative_prompt = """
photorealistic, 3d render, modern, ugly, blurry, low quality,
watermark, signature, text, deformed, bad anatomy
"""

# ========== 生成图片 ==========
print("\n正在生成图片（CPU）...")

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=10,      
    guidance_scale=2,          
    width=512,
    height=512
).images[0]

# ========== 保存图片 ==========
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"watercolor_{timestamp}.png"
image.save(filename)

print(f"\n图片已保存: {filename}")
print(f"   保存路径: D:\\sd_cpu_project\\{filename}")
print("=" * 60)