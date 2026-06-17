"""
模型对比测试：原始SD1.5 vs UNet微调 vs LoRA微调
同一组Prompt，三种模型生成结果对比
"""
import os, torch
from diffusers import StableDiffusionPipeline
from PIL import Image

device = "cuda"
dtype = torch.float16
base_model = "runwayml/stable-diffusion-v1-5"

# 测试用古诗 prompt
test_prompts = [
    "Chinese ink wash painting style, a boat on a misty river with distant mountains, traditional ink brush painting, shuimo, minimalist, poetic",
    "Chinese ink wash painting style, a lonely figure under the moon, traditional ink brush painting, black and white, elegant",
    "Chinese ink wash painting style, birds flying over a lake at sunset, traditional ink brush painting, serene",
    "Chinese ink wash painting style, bamboo forest in the wind, traditional ink brush painting, simple brushstrokes",
]

output_dir = "./comparison_results"
os.makedirs(output_dir, exist_ok=True)

# ========================================
# 1. 原始 SD v1.5
# ========================================
print("=" * 60)
print("对比测试: 原始SD1.5 vs UNet微调 vs LoRA微调")
print("=" * 60)

print("\n[1/3] 原始 SD v1.5...")
pipe_orig = StableDiffusionPipeline.from_pretrained(
    base_model, torch_dtype=dtype, safety_checker=None
).to(device)

for i, prompt in enumerate(test_prompts):
    img = pipe_orig(prompt, num_inference_steps=25, guidance_scale=7.5,
                     width=512, height=512).images[0]
    img.save(f"{output_dir}/orig_{i}.png")
    print(f"  生成 orig_{i}.png")

del pipe_orig
torch.cuda.empty_cache()

# ========================================
# 2. UNet 常规微调
# ========================================
print("\n[2/3] UNet 常规微调...")
pipe_unet = StableDiffusionPipeline.from_pretrained(
    base_model, torch_dtype=dtype, safety_checker=None
).to(device)

# 替换 UNet 为微调后的权重
from diffusers import UNet2DConditionModel
unet_tuned = UNet2DConditionModel.from_pretrained(
    "./unet_output", torch_dtype=dtype
).to(device)
pipe_unet.unet = unet_tuned

for i, prompt in enumerate(test_prompts):
    img = pipe_unet(prompt, num_inference_steps=25, guidance_scale=7.5,
                     width=512, height=512).images[0]
    img.save(f"{output_dir}/unet_{i}.png")
    print(f"  生成 unet_{i}.png")

del pipe_unet, unet_tuned
torch.cuda.empty_cache()

# ========================================
# 3. LoRA 微调
# ========================================
print("\n[3/3] LoRA 微调...")

has_lora = False
lora_dir = "./lora_output"
# 优先使用diffusers格式
lora_diffusers = os.path.join(lora_dir, "diffusers_format")
if os.path.exists(lora_diffusers):
    lora_load_path = lora_diffusers
else:
    lora_load_path = lora_dir

if os.path.exists(lora_load_path) and os.path.isdir(lora_load_path):
    try:
        from peft import PeftModel
        from diffusers import UNet2DConditionModel

        # 方法1: 尝试 PeftModel 加载
        base_unet = UNet2DConditionModel.from_pretrained(
            base_model, subfolder="unet", torch_dtype=dtype
        )
        peft_unet = PeftModel.from_pretrained(base_unet, lora_load_path)
        peft_unet = peft_unet.merge_and_unload()  # 合并LoRA到UNet

        pipe_lora = StableDiffusionPipeline.from_pretrained(
            base_model, torch_dtype=dtype, safety_checker=None
        ).to(device)
        pipe_lora.unet = peft_unet
        print("  已加载 LoRA 权重 (PeftModel)")

        for i, prompt in enumerate(test_prompts):
            img = pipe_lora(prompt, num_inference_steps=25, guidance_scale=7.5,
                             width=512, height=512).images[0]
            img.save(f"{output_dir}/lora_{i}.png")
            print(f"  生成 lora_{i}.png")

        has_lora = True
        del pipe_lora, peft_unet, base_unet
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"  LoRA 加载失败: {e}")
        has_lora = False
else:
    print("  lora_output/ 不存在，跳过 LoRA")

# ========================================
# 4. 拼接对比图（水平排列：原始 | UNet | LoRA）
# ========================================
print("\n生成对比拼接图...")
for i in range(len(test_prompts)):
    images = []
    for prefix in ["orig", "unet"] + (["lora"] if has_lora else []):
        path = f"{output_dir}/{prefix}_{i}.png"
        if os.path.exists(path):
            images.append(Image.open(path))

    if len(images) >= 2:
        w, h = images[0].size
        combined = Image.new("RGB", (w * len(images), h))
        for j, img in enumerate(images):
            combined.paste(img, (j * w, 0))
        combined.save(f"{output_dir}/compare_{i}.png")
        print(f"  拼接图: compare_{i}.png")

print(f"\nDone! 所有结果保存: {output_dir}/")
print(f"  原始SD:  orig_0~3.png")
print(f"  UNet:    unet_0~3.png")
print(f"  LoRA:    lora_0~3.png")
print(f"  对比图:  compare_0~3.png")

