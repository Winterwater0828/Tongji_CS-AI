"""
诗句→水墨画 推理脚本
直接输入中文诗句，生成水墨画
"""
import torch, os, argparse
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from peft import PeftModel

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lora", type=str, default="./lora_poem")
    p.add_argument("--poem", type=str, required=True, help="输入诗句，如: 山有木兮木有枝 心悦君兮君不知")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--output", type=str, default="poem_result.png")
    return p.parse_args()

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    base = "runwayml/stable-diffusion-v1-5"

    print(f"Loading LoRA: {args.lora}")
    base_unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=dtype).to(device)
    peft_unet = PeftModel.from_pretrained(base_unet, args.lora)
    peft_unet = peft_unet.merge_and_unload()

    pipe = StableDiffusionPipeline.from_pretrained(base, torch_dtype=dtype, safety_checker=None).to(device)
    pipe.unet = peft_unet

    # 纯诗句 Prompt，不加画面描述
    prompt = f"ink wash painting, Chinese poem: {args.poem}, traditional shuimo style"
    neg = "photorealistic, 3d, modern, color photo, watermark, text, ugly, low quality"

    print(f"Poem: {args.poem}")
    print("Generating...")
    img = pipe(prompt, negative_prompt=neg, num_inference_steps=args.steps,
               guidance_scale=args.guidance, width=512, height=512).images[0]
    img.save(args.output)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
