"""
换几个画面感强的诗句，LoRA vs 原始SD 对比
选出效果最好的一张放报告
"""
import torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from peft import PeftModel

device = "cuda"; dtype = torch.float16
base = "runwayml/stable-diffusion-v1-5"
neg = "photorealistic, 3d, modern, ugly, blurry, low quality, watermark, text, color photo, vibrant colors, western art"

# 画面感最强的三句诗（每个都很适合水墨画）
poems = [
    ("孤舟蓑笠翁",
     "Chinese ink wash painting, masterpiece, best quality, "
     "a solitary small boat on a vast snowy river, an old fisherman in straw rain cape wearing a bamboo hat, "
     "distant misty mountains, falling snowflakes, cold winter atmosphere, "
     "minimalist composition with large empty space, wet ink strokes, "
     "traditional Chinese shuimo landscape, Song dynasty aesthetic, poetic solitude, black white grey"),

    ("明月松间照",
     "Chinese ink wash painting, masterpiece, best quality, "
     "bright full moon shining through ancient pine trees in a mountain forest, "
     "a clear stream flowing over smooth stones reflecting moonlight, "
     "misty night atmosphere, subtle light and shadow, "
     "traditional Chinese shuimo landscape, elegant brushwork, poetic tranquility, black white grey"),

    ("小荷才露尖尖角",
     "Chinese ink wash painting, masterpiece, best quality, "
     "a delicate lotus bud just emerging from the water surface, "
     "a tiny dragonfly perched on the tip of the lotus bud, ripples on the pond, "
     "simple elegant composition, fresh summer morning feeling, "
     "traditional Chinese shuimo style, minimalist brushwork, poetic, black white grey"),
]

try:
    # === LoRA ===
    print("=" * 50)
    print("LoRA Model")
    print("=" * 50)
    base_unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=dtype).to(device)
    peft_unet = PeftModel.from_pretrained(base_unet, "./lora_poem_150")
    peft_unet = peft_unet.merge_and_unload()
    pipe_lora = StableDiffusionPipeline.from_pretrained(base, torch_dtype=dtype, safety_checker=None).to(device)
    pipe_lora.unet = peft_unet

    for name, prompt in poems:
        img = pipe_lora(prompt, negative_prompt=neg, num_inference_steps=25,
                         guidance_scale=7.5, width=512, height=512).images[0]
        fname = f"demo_lora_{name}.png"
        img.save(fname)
        print(f"  {fname}")

    del pipe_lora, peft_unet, base_unet; torch.cuda.empty_cache()
except Exception as e:
    print(f"LoRA failed: {e}")

# === 原始 SD ===
print("\n" + "=" * 50)
print("Original SD v1.5 (for comparison)")
print("=" * 50)
pipe_orig = StableDiffusionPipeline.from_pretrained(base, torch_dtype=dtype, safety_checker=None).to(device)

for name, prompt in poems:
    img = pipe_orig(prompt, negative_prompt=neg, num_inference_steps=25,
                     guidance_scale=7.5, width=512, height=512).images[0]
    fname = f"demo_orig_{name}.png"
    img.save(fname)
    print(f"  {fname}")

del pipe_orig; torch.cuda.empty_cache()

print("\nDone! Compare:")
print("  demo_lora_*.png  vs  demo_orig_*.png")
print("  Pick the best one for your report.")
