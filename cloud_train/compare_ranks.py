"""
LoRA Rank 对比：r=8 vs r=16 vs r=32

"""
import torch, os, time
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from peft import PeftModel

device = "cuda"; dtype = torch.float16
base = "runwayml/stable-diffusion-v1-5"
output = "./rank_comparison"
os.makedirs(output, exist_ok=True)

prompt = (
    "Chinese ink wash painting, masterpiece, best quality, "
    "a solitary small boat on a vast snowy river, an old fisherman in straw rain cape, "
    "distant misty mountains, falling snowflakes, cold winter atmosphere, "
    "minimalist composition with large empty space, wet ink strokes, "
    "traditional Chinese shuimo landscape, poetic solitude, black white grey"
)
neg = "photorealistic, 3d, modern, ugly, blurry, low quality, watermark, text, color photo"

ranks = {
    "r8":  "./lora_poem_150_r8",
    "r16": "./lora_poem_150",
    "r32": "./lora_poem_150_r32",
}

results = {}
for name, path in ranks.items():
    if not os.path.exists(path):
        print(f"[SKIP] {name}: {path} not found")
        continue

    print(f"\n[{name}] Loading & generating...")
    t0 = time.time()
    base_unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=dtype).to(device)
    peft_unet = PeftModel.from_pretrained(base_unet, path)
    peft_unet = peft_unet.merge_and_unload()
    pipe = StableDiffusionPipeline.from_pretrained(base, torch_dtype=dtype, safety_checker=None).to(device)
    pipe.unet = peft_unet

    img = pipe(prompt, negative_prompt=neg, num_inference_steps=25,
               guidance_scale=7.5, width=512, height=512).images[0]
    elapsed = time.time() - t0

    # 计算参数量
    from peft import PeftConfig
    config = PeftConfig.from_pretrained(path)
    r = config.r
    params_est = r * 0.45  # 约 0.45M per rank

    fname = f"{output}/rank_{name}.png"
    img.save(fname)
    results[name] = (r, params_est)
    print(f"  Saved: {fname}  |  Rank={r}  |  ~{params_est:.0f}M params  |  Time: {elapsed:.0f}s")
    del pipe, peft_unet, base_unet; torch.cuda.empty_cache()

# 总结
print("\n" + "=" * 50)
print("Rank 对比总结")
print("=" * 50)
print(f"{'Rank':<8} {'Parms':<8} {'File'}")
for name, (r, p) in results.items():
    print(f"r={r:<6} ~{p:.0f}M     rank_{name}.png")

print(f"\nFiles in: {output}/")

