"""
诗句→水墨画 LoRA 训练
Prompt 直接用中文诗句原文，不加画面描述
推理时：输入诗句 → 输出水墨画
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
from peft import LoraConfig, get_peft_model

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="../training_data_poem/poem")
    p.add_argument("--output_dir", type=str, default="./lora_poem")
    p.add_argument("--pretrained_model", type=str, default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", type=str, default="cosine")
    p.add_argument("--lr_warmup_steps", type=int, default=500)
    p.add_argument("--max_train_steps", type=int, default=2000)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mixed_precision", type=str, default="fp16")
    return p.parse_args()

class PoemDataset(Dataset):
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
    model_name = args.pretrained_model

    # --- 加载模型 ---
    print("Loading model...")
    tokenizer = CLIPTokenizer.from_pretrained(model_name, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_name, subfolder="text_encoder", torch_dtype=dtype).to(device)
    vae = AutoencoderKL.from_pretrained(model_name, subfolder="vae", torch_dtype=dtype).to(device)
    unet = UNet2DConditionModel.from_pretrained(model_name, subfolder="unet", torch_dtype=dtype).to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(model_name, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # --- LoRA ---
    print("Config LoRA...")
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        lora_dropout=0.1,
        bias="none",
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    # --- 数据 ---
    dataset = PoemDataset(args.data_dir, tokenizer, args.resolution)
    print(f"Dataset: {len(dataset)} poem-image pairs")
    loader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True, num_workers=4)

    # --- 优化器 ---
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(unet.parameters(), lr=args.learning_rate)
        print("Using 8-bit AdamW")
    except ImportError:
        optimizer = torch.optim.AdamW(unet.parameters(), lr=args.learning_rate)

    lr_scheduler = get_scheduler(args.lr_scheduler, optimizer=optimizer,
                                  num_warmup_steps=args.lr_warmup_steps,
                                  num_training_steps=args.max_train_steps)

    # --- 训练 ---
    print(f"\nTraining {args.max_train_steps} steps | Batch={args.train_batch_size}x{args.gradient_accumulation_steps}")
    unet.train()
    scaler = torch.cuda.amp.GradScaler(enabled=args.mixed_precision == "fp16")
    global_step = 0

    while global_step < args.max_train_steps:
        for batch in loader:
            if global_step >= args.max_train_steps:
                break

            pixel = batch["pixel_values"].to(device, dtype=dtype)
            ids = batch["input_ids"].to(device)

            with torch.no_grad():
                latents = vae.encode(pixel).latent_dist.sample() * vae.config.scaling_factor
            noise = torch.randn_like(latents)
            t = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                              (latents.shape[0],), device=device).long()
            noisy = noise_scheduler.add_noise(latents, noise, t)

            with torch.no_grad():
                enc = text_encoder(ids)[0]

            with torch.cuda.amp.autocast(enabled=args.mixed_precision == "fp16"):
                pred = unet(noisy, t, enc).sample
                loss = F.mse_loss(pred, noise) / args.gradient_accumulation_steps

            scaler.scale(loss).backward()

            if (global_step + 1) % args.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                lr_scheduler.step()
                optimizer.zero_grad()

            if global_step % 50 == 0:
                print(f"  Step {global_step}/{args.max_train_steps} | "
                      f"Loss: {loss.item()*args.gradient_accumulation_steps:.4f} | "
                      f"LR: {lr_scheduler.get_last_lr()[0]:.2e}")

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
    print(f"\nDone! Saved to {args.output_dir}")
    print(f"Inference: input a poem verse -> get ink wash painting")


if __name__ == "__main__":
    main()
