"""
常规 UNet 微调 - 直接更新 UNet 权重
使用:
    python train_unet.py --data_dir ../training_data_small/paint4poem --output_dir ./unet_output
"""
import argparse, os, json
from pathlib import Path
import torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from diffusers import StableDiffusionPipeline, DDPMScheduler, UNet2DConditionModel, AutoencoderKL
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel, CLIPTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="../training_data_small/paint4poem")
    p.add_argument("--output_dir", type=str, default="./unet_output")
    p.add_argument("--pretrained_model", type=str, default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--lr_scheduler", type=str, default="cosine")
    p.add_argument("--lr_warmup_steps", type=int, default=200)
    p.add_argument("--max_train_steps", type=int, default=800)
    p.add_argument("--save_steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mixed_precision", type=str, default="fp16")
    p.add_argument("--gradient_checkpointing", action="store_true", default=True)
    return p.parse_args()


class Paint4PoemDataset(Dataset):
    def __init__(self, data_dir, tokenizer, resolution=512):
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.resolution = resolution
        md = self.data_dir / "metadata.jsonl"
        if not md.exists():
            raise FileNotFoundError(f"Missing {md}")
        self.samples = []
        with open(md, "r", encoding="utf-8") as f:
            for line in f:
                s = json.loads(line.strip())
                if (self.data_dir / s["file_name"]).exists():
                    self.samples.append(s)
        self.transform = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = Image.open(self.data_dir / s["file_name"]).convert("RGB")
        pixel = self.transform(img)
        tok = self.tokenizer(s["text"], padding="max_length",
                             max_length=self.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt")
        return {"pixel_values": pixel, "input_ids": tok.input_ids[0]}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if args.mixed_precision == "fp16" else torch.float32
    print(f"Device: {device} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GB")

    # --- 加载模型 ---
    print("Loading base model...")
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model, subfolder="text_encoder",
                                                  torch_dtype=dtype).to(device)
    vae = AutoencoderKL.from_pretrained(args.pretrained_model, subfolder="vae", torch_dtype=dtype).to(device)
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model, subfolder="unet", torch_dtype=dtype).to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model, subfolder="scheduler")

    # 冻结 VAE 和 Text Encoder，只训练 UNet
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # 为了节省显存，只训练 UNet 的 attention 层和部分 decoder 层
    # 冻结 VAE 编码相关层、低层卷积
    trainable_count = 0
    for name, param in unet.named_parameters():
        # 只训练 attention 相关层和上采样层（对风格影响最大的部分）
        if any(k in name for k in ["attn2", "up_blocks", "mid_block"]):
            param.requires_grad = True
            trainable_count += param.numel()
        else:
            param.requires_grad = False
    print(f"Trainable UNet params: {trainable_count/1e6:.1f}M / {sum(p.numel() for p in unet.parameters())/1e6:.1f}M")

    # 梯度检查点省显存
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    # --- 数据 ---
    print("Loading dataset...")
    dataset = Paint4PoemDataset(args.data_dir, tokenizer, args.resolution)
    loader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True, num_workers=2)

    # --- 优化器 ---
    trainable = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    lr_scheduler = get_scheduler(args.lr_scheduler, optimizer=optimizer,
                                  num_warmup_steps=args.lr_warmup_steps,
                                  num_training_steps=args.max_train_steps)

    # --- 训练 ---
    print(f"Training {args.max_train_steps} steps | Effective batch={args.train_batch_size*args.gradient_accumulation_steps}")
    unet.train()
    global_step, accum_loss = 0, 0.0

    while global_step < args.max_train_steps:
        for batch in loader:
            if global_step >= args.max_train_steps:
                break

            pixel = batch["pixel_values"].to(device, dtype=dtype)
            ids = batch["input_ids"].to(device)

            with torch.no_grad():
                latents = vae.encode(pixel).latent_dist.sample() * vae.config.scaling_factor
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                       (latents.shape[0],), device=device).long()
            noisy = noise_scheduler.add_noise(latents, noise, timesteps)

            with torch.no_grad():
                enc = text_encoder(ids)[0]

            with torch.cuda.amp.autocast(enabled=args.mixed_precision == "fp16"):
                pred = unet(noisy, timesteps, enc).sample
                loss = F.mse_loss(pred, noise) / args.gradient_accumulation_steps

            loss.backward()
            accum_loss += loss.item() * args.gradient_accumulation_steps

            if (global_step + 1) % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if global_step % 50 == 0:
                print(f"  Step {global_step}/{args.max_train_steps} | Loss: {accum_loss:.4f} | LR: {lr_scheduler.get_last_lr()[0]:.2e}")
                accum_loss = 0.0

            if global_step > 0 and global_step % args.save_steps == 0:
                sp = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                os.makedirs(sp, exist_ok=True)
                unet.save_pretrained(sp)
                print(f"  Saved: {sp}")

            global_step += 1

    # --- 保存 ---
    os.makedirs(args.output_dir, exist_ok=True)
    unet.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Done! Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
