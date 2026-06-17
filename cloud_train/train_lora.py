"""
古诗转水墨画 - LoRA 训练脚本
使用:
    python train_lora.py --data_dir ./training_data/paint4poem --output_dir ./lora_output

"""

import argparse
import os
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from diffusers import (
    StableDiffusionPipeline,
    DDPMScheduler,
    UNet2DConditionModel,
    AutoencoderKL,
)
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model, TaskType


# ============================================================
# 配置参数
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./training_data/paint4poem",
                        help="训练数据目录（包含 metadata.jsonl 和图片）")
    parser.add_argument("--output_dir", type=str, default="./lora_output",
                        help="LoRA 权重输出目录")
    parser.add_argument("--pretrained_model", type=str,
                        default="runwayml/stable-diffusion-v1-5",
                        help="基础模型HF名称: runwayml/stable-diffusion-v1-5 或 stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", type=str, default="cosine")
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--max_train_steps", type=int, default=3000)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--lora_rank", type=int, default=16,
                        help="LoRA rank，越大效果越细但模型越大")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", type=str, default="fp16",
                        choices=["no", "fp16", "bf16"])
    parser.add_argument("--use_8bit_adam", action="store_true", default=True,
                        help="使用 8-bit Adam 优化器节省显存")
    return parser.parse_args()


# ============================================================
# 数据集
# ============================================================
class Paint4PoemDataset(Dataset):
    """古诗水墨画数据集"""

    def __init__(self, data_dir: str, tokenizer: CLIPTokenizer, resolution: int = 512):
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.resolution = resolution

        # 读取 metadata.jsonl
        import json
        metadata_path = self.data_dir / "metadata.jsonl"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"找不到 {metadata_path}！请先在本地运行 prepare_dataset.py"
            )

        self.samples = []
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                sample = json.loads(line.strip())
                img_path = self.data_dir / sample["file_name"]
                if img_path.exists():
                    self.samples.append({
                        "image": str(img_path),
                        "text": sample["text"],
                    })

        print(f"加载 {len(self.samples)} 条训练数据")

        # 图像预处理
        self.image_transform = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),  # 归一到 [-1, 1]
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 加载并处理图像
        image = Image.open(sample["image"]).convert("RGB")
        image_tensor = self.image_transform(image)

        # Tokenize 文本
        text_input = self.tokenizer(
            sample["text"],
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        return {
            "pixel_values": image_tensor,
            "input_ids": text_input.input_ids[0],
            "attention_mask": text_input.attention_mask[0],
        }


# ============================================================
# 主训练流程
# ============================================================
def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    print(f"GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # ----------------------------------------------------------
    # 1. 加载基础模型组件
    # ----------------------------------------------------------
    dtype = torch.float16 if args.mixed_precision == "fp16" else torch.float32

    # 从本地或 HuggingFace 加载
    # 如果已下载到本地，改用本地路径
    model_name = args.pretrained_model

    tokenizer = CLIPTokenizer.from_pretrained(
        model_name, subfolder="tokenizer"
    )
    text_encoder = CLIPTextModel.from_pretrained(
        model_name, subfolder="text_encoder", torch_dtype=dtype
    ).to(device)
    vae = AutoencoderKL.from_pretrained(
        model_name, subfolder="vae", torch_dtype=dtype
    ).to(device)
    unet = UNet2DConditionModel.from_pretrained(
        model_name, subfolder="unet", torch_dtype=dtype
    ).to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(
        model_name, subfolder="scheduler"
    )

    # VAE 和 text_encoder 冻结参数（不训练）
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # ----------------------------------------------------------
    # 2. 为 UNet 添加 LoRA
    # ----------------------------------------------------------
    print("\n配置 LoRA")
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        target_modules=[
            "to_q", "to_k", "to_v", "to_out.0",  # Self-Attention
            "ff.net.0.proj", "ff.net.2",           # Feed-Forward (可选)
        ],
        lora_dropout=0.1,
        bias="none",
    )

    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    # ----------------------------------------------------------
    # 3. 数据集和 DataLoader
    # ----------------------------------------------------------
    print("\n准备训练数据")
    train_dataset = Paint4PoemDataset(
        data_dir=args.data_dir,
        tokenizer=tokenizer,
        resolution=args.resolution,
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    # ----------------------------------------------------------
    # 4. 优化器和学习率调度
    # ----------------------------------------------------------
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(
                unet.parameters(),
                lr=args.learning_rate,
            )
        except ImportError:
            optimizer = torch.optim.AdamW(unet.parameters(), lr=args.learning_rate)
    else:
        optimizer = torch.optim.AdamW(unet.parameters(), lr=args.learning_rate)

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    # ----------------------------------------------------------
    # 5. 训练循环
    # ----------------------------------------------------------
    print(f"\n开始训练：共 {args.max_train_steps} 步")
    print(f"   Batch Size: {args.train_batch_size}")
    print(f"   Gradient Accumulation: {args.gradient_accumulation_steps}")
    print(f"   有效 Batch Size: {args.train_batch_size * args.gradient_accumulation_steps}")
    print("=" * 60)

    unet.train()
    global_step = 0
    scaler = torch.cuda.amp.GradScaler(enabled=args.mixed_precision == "fp16")

    while global_step < args.max_train_steps:
        for batch in train_dataloader:
            if global_step >= args.max_train_steps:
                break

            pixel_values = batch["pixel_values"].to(device, dtype=dtype)
            input_ids = batch["input_ids"].to(device)

            # Encode 图像 → latent
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

            # 添加噪声
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],), device=device
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # Encode 文本
            with torch.no_grad():
                encoder_hidden_states = text_encoder(input_ids)[0]

            # 预测噪声
            with torch.cuda.amp.autocast(enabled=args.mixed_precision == "fp16"):
                noise_pred = unet(
                    noisy_latents, timesteps, encoder_hidden_states
                ).sample
                loss = F.mse_loss(noise_pred, noise)

            # 反向传播
            loss = loss / args.gradient_accumulation_steps
            scaler.scale(loss).backward()

            if (global_step + 1) % args.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                lr_scheduler.step()
                optimizer.zero_grad()

            # 日志
            if global_step % 50 == 0:
                print(f"  Step {global_step}/{args.max_train_steps} | "
                      f"Loss: {loss.item() * args.gradient_accumulation_steps:.4f} | "
                      f"LR: {lr_scheduler.get_last_lr()[0]:.2e}")

            # 保存 checkpoint
            if global_step > 0 and global_step % args.save_steps == 0:
                save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                os.makedirs(save_path, exist_ok=True)
                unet.save_pretrained(save_path)
                print(f"\n Checkpoint 保存: {save_path}")

            global_step += 1

    # ----------------------------------------------------------
    # 6. 保存最终模型（PEFT格式 + Diffusers格式双保存）
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("训练完成")
    os.makedirs(args.output_dir, exist_ok=True)

    # 方式1: PEFT 原生保存（训练可用）
    unet.save_pretrained(args.output_dir)

    # 方式2: Diffusers 格式（用于 load_lora_weights 推理）
    pipe_save = StableDiffusionPipeline.from_pretrained(
        model_name, torch_dtype=dtype, safety_checker=None
    )
    pipe_save.unet = unet  # 已经peft包装
    pipe_save.save_pretrained(os.path.join(args.output_dir, "diffusers_format"))

    tokenizer.save_pretrained(args.output_dir)

    print(f"   LoRA 权重已保存到: {args.output_dir}")
    print(f"   PEFT格式:  {args.output_dir}/")
    print(f"   Diffusers:  {args.output_dir}/diffusers_format/")


if __name__ == "__main__":
    main()
