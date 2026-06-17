"""
参数调优实验：扩散步数 + 引导强度 

"""
import os, time, torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from peft import PeftModel

device = "cuda"
dtype = torch.float16
base = "runwayml/stable-diffusion-v1-5"
output = "./param_tuning"
os.makedirs(output, exist_ok=True)

# 固定测试 prompt（一个最具代表性的）
prompt = "Chinese ink wash painting style, a quiet mountain scene with misty river and pine trees, traditional ink brush painting, shuimo, minimalist, elegant, black and white, poetic atmosphere"
neg = "photorealistic, 3d render, modern, ugly, blurry, low quality, watermark, text, photo, color photo, vibrant colors, western art style"

# 加载 LoRA 模型
print("Loading LoRA model...")
base_unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=dtype).to(device)
peft_unet = PeftModel.from_pretrained(base_unet, "./lora_output")
peft_unet = peft_unet.merge_and_unload()
pipe = StableDiffusionPipeline.from_pretrained(base, torch_dtype=dtype, safety_checker=None).to(device)
pipe.unet = peft_unet

# ============================================================
# 5.7.1 扩散步数对比 (num_inference_steps)
# ============================================================
print("\n" + "=" * 50)
print("5.7.1 扩散步数对比")
print("=" * 50)

steps_list = [10, 15, 20, 25, 30]
for s in steps_list:
    t0 = time.time()
    img = pipe(prompt, negative_prompt=neg, num_inference_steps=s,
               guidance_scale=7.5, width=512, height=512).images[0]
    elapsed = time.time() - t0
    img.save(f"{output}/steps_{s:02d}.png")
    print(f"  steps={s:2d}  |  推理时间: {elapsed:.1f}s  →  steps_{s:02d}.png")

# ============================================================
# 5.7.2 引导强度对比 (guidance_scale)
# ============================================================
print("\n" + "=" * 50)
print("5.7.2 引导强度对比")
print("=" * 50)

guidance_list = [3, 5, 7.5, 10, 15]
for g in guidance_list:
    img = pipe(prompt, negative_prompt=neg, num_inference_steps=25,
               guidance_scale=g, width=512, height=512).images[0]
    # 评价
    if g <= 3:    comment = "模糊，细节少"
    elif g <= 5:  comment = "柔和，部分细节丢失"
    elif g <= 8:  comment = "平衡最佳"
    elif g <= 12: comment = "细节丰富，略有过度"
    else:         comment = "过饱和/伪影"
    img.save(f"{output}/guidance_{g}.png")
    print(f"  guidance={g}  |  {comment}  →  guidance_{g}.png")

del pipe, peft_unet, base_unet; torch.cuda.empty_cache()


print(f"\nDone! 推断参数对比图: {output}/")
print(f"  steps_10~30.png ")
print(f"  guidance_3~15.png ")

