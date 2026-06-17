"""
最终对比测试 - 5首古诗 × 3种模型 = 15张图
"""
import os, torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from peft import PeftModel

device = "cuda"
dtype = torch.float16
base = "runwayml/stable-diffusion-v1-5"
output = "./final_comparison"
os.makedirs(output, exist_ok=True)

# 5首古诗 prompt，带训练时使用的水墨画风格前缀
poems = [
    ("山有木兮木有枝",
     "Chinese ink wash painting style, a quiet mountain scene, trees with lush branches on a hillside, a person gazing at the distant trees with hidden longing, misty river below, traditional ink brush painting, shuimo, minimalist, elegant, romantic melancholy, poetic atmosphere"),
    ("海内存知己",
     "Chinese ink wash painting style, two friends standing on a high cliff overlooking the vast ocean, sea waves and distant mountains, birds flying in the sky, feelings of connection despite distance, traditional ink brush painting, shuimo, expansive, serene, poetic atmosphere"),
    ("感时花溅泪",
     "Chinese ink wash painting style, delicate flowers with morning dew drops like tears on petals, a bird perched on a branch looking startled, spring garden scene with melancholic mood, traditional ink brush painting, shuimo, emotional, delicate, poetic atmosphere"),
    ("劝君更尽一杯酒",
     "Chinese ink wash painting style, two people drinking wine at a pavilion, one raising a cup in farewell, ancient Chinese frontier gate and desert visible in the distance, willow trees, parting sadness, traditional ink brush painting, shuimo, emotional, minimalist, poetic atmosphere"),
    ("冠盖满京华",
     "Chinese ink wash painting style, bustling ancient Chinese capital city with grand buildings and crowds in the background, a single lonely scholar figure standing alone in the foreground looking out of place, contrast between prosperity and solitude, traditional ink brush painting, shuimo, melancholic, poetic atmosphere"),
]

# ==============================================================
# 1. 原始 SD v1.5（基准）
# ==============================================================
# 水墨画专用负向提示词
neg = "photorealistic, 3d render, modern, ugly, blurry, low quality, watermark, text, photo, color photo, vibrant colors, western art style, oil painting"

print("[1/3] Original SD v1.5...")
pipe_orig = StableDiffusionPipeline.from_pretrained(base, torch_dtype=dtype, safety_checker=None).to(device)
for i, (title, prompt) in enumerate(poems):
    img = pipe_orig(prompt, negative_prompt=neg, num_inference_steps=25, guidance_scale=7.5, width=512, height=512).images[0]
    img.save(f"{output}/01_orig_{i}_{title}.png")
    print(f"  01_orig_{i}_{title}.png")
del pipe_orig; torch.cuda.empty_cache()

# ==============================================================
# 2. UNet 常规微调
# ==============================================================
print("[2/3] UNet Fine-tuned...")
pipe_unet = StableDiffusionPipeline.from_pretrained(base, torch_dtype=dtype, safety_checker=None).to(device)
unet_tuned = UNet2DConditionModel.from_pretrained("./unet_output", torch_dtype=dtype).to(device)
pipe_unet.unet = unet_tuned
for i, (title, prompt) in enumerate(poems):
    img = pipe_unet(prompt, negative_prompt=neg, num_inference_steps=25, guidance_scale=7.5, width=512, height=512).images[0]
    img.save(f"{output}/02_unet_{i}_{title}.png")
    print(f"  02_unet_{i}_{title}.png")
del pipe_unet, unet_tuned; torch.cuda.empty_cache()

# ==============================================================
# 3. LoRA 微调
# ==============================================================
print("[3/3] LoRA Fine-tuned...")
try:
    base_unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=dtype).to(device)
    peft_unet = PeftModel.from_pretrained(base_unet, "./lora_output")
    peft_unet = peft_unet.merge_and_unload()
    pipe_lora = StableDiffusionPipeline.from_pretrained(base, torch_dtype=dtype, safety_checker=None).to(device)
    pipe_lora.unet = peft_unet
    for i, (title, prompt) in enumerate(poems):
        img = pipe_lora(prompt, negative_prompt=neg, num_inference_steps=25, guidance_scale=7.5, width=512, height=512).images[0]
        img.save(f"{output}/03_lora_{i}_{title}.png")
        print(f"  03_lora_{i}_{title}.png")
    del pipe_lora, peft_unet, base_unet; torch.cuda.empty_cache()
except Exception as e:
    print(f"  LoRA skipped: {e}")


