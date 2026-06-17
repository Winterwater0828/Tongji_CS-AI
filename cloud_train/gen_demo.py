"""
演示生成：柳外轻雷池上雨，雨声滴碎荷声
用于报告重点展示效果
"""
import torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from peft import PeftModel

device = "cuda"
dtype = torch.float16
base = "runwayml/stable-diffusion-v1-5"

print("Loading LoRA poem model...")
base_unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=dtype).to(device)
peft_unet = PeftModel.from_pretrained(base_unet, "./lora_poem_150")
peft_unet = peft_unet.merge_and_unload()

pipe = StableDiffusionPipeline.from_pretrained(base, torch_dtype=dtype, safety_checker=None).to(device)
pipe.unet = peft_unet

# 精细 Prompt
prompt = (
    "masterpiece, best quality, ink wash painting, Chinese poem scene, "
    "willow trees by a lotus pond in summer rain, distant gentle thunder over the horizon, "
    "raindrops falling on broad lotus leaves creating ripples, "
    "misty atmosphere, raindrops shattering the silence on lotus leaves, "
    "traditional Chinese shuimo style, minimalist elegant brushwork, "
    "wet ink texture, black and white with subtle grey wash, "
    "poetic tranquility, Song dynasty landscape painting aesthetic"
)

neg = (
    "photorealistic, 3d render, modern, ugly, blurry, low quality, "
    "watermark, signature, text, deformed, bad anatomy, "
    "color photo, vibrant colors, western oil painting, cartoon"
)

print("Generating... (25 steps)")
img = pipe(prompt, negative_prompt=neg, num_inference_steps=25,
           guidance_scale=7.5, width=512, height=512).images[0]

img.save("demo_liuwai_leisheng_chiheyusheng.png")
print("Saved: demo_liuwai_leisheng_chiheyusheng.png")

# 再生成一张 768x768 高清版
print("Generating HD version (768x768, 30 steps)...")
img_hd = pipe(prompt, negative_prompt=neg, num_inference_steps=30,
              guidance_scale=7.5, width=768, height=768).images[0]
img_hd.save("demo_liuwai_leisheng_chiheyusheng_HD.png")
print("Saved: demo_liuwai_leisheng_chiheyusheng_HD.png")

print("\nDone! Two images ready for report.")
