"""
本地推理脚本 - 加载 LoRA 权重生成水墨画
在本地 CPU 或云端 GPU 均可运行

使用方法:
    python inference_with_lora.py --lora_path ./lora_output --prompt "山有木兮木有枝 心悦君兮君不知"
"""

import argparse
import os
import torch
from diffusers import StableDiffusionPipeline


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, required=True,
                        help="LoRA 权重路径")
    parser.add_argument("--base_model", type=str,
                        default="runwayml/stable-diffusion-v1-5",
                        help="基础模型")
    parser.add_argument("--prompt", type=str,
                        default="Chinese ink wash painting, mountains and water, traditional, elegant",
                        help="生成提示词")
    parser.add_argument("--negative_prompt", type=str,
                        default="photorealistic, 3d, modern, ugly, blurry, low quality, watermark, text, photo",
                        help="负向提示词")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--output", type=str, default="watercolor_lora.png")
    parser.add_argument("--device", type=str, default="cuda",
                        choices=["cuda", "cpu"])
    return parser.parse_args()


def main():
    args = parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"使用设备: {device}")

    # ----------------------------------------------------------
    # 1. 加载基础模型
    # ----------------------------------------------------------
    print(f"\n加载基础模型: {args.base_model}")
    pipe = StableDiffusionPipeline.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)

    # ----------------------------------------------------------
    # 2. 加载 LoRA 权重
    # ----------------------------------------------------------
    print(f"加载 LoRA 权重: {args.lora_path}")
    pipe.unet.load_adapter(args.lora_path)

    # ----------------------------------------------------------
    # 3. 构建水墨画 prompt
    # ----------------------------------------------------------
    full_prompt = f"Chinese ink wash painting style, {args.prompt}, traditional ink brush painting, shuimo, black and white, minimalist, poetic"

    print(f"\n生成参数:")
    print(f"   Prompt: {full_prompt}")
    print(f"   Steps: {args.steps}")
    print(f"   Guidance Scale: {args.guidance_scale}")
    print(f"   Size: 512x512")

    # ----------------------------------------------------------
    # 4. 生成图片
    # ----------------------------------------------------------
    print("\n正在生成...")
    with torch.no_grad():
        image = pipe(
            prompt=full_prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            width=512,
            height=512,
        ).images[0]

    image.save(args.output)
    print(f"\n图片已保存: {args.output}")


if __name__ == "__main__":
    main()
