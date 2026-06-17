"""
模型转换脚本 - 将训练好的 LoRA 模型转为 OpenVINO 格式（CPU 推理）
在云端 GPU 运行（转换需要 PyTorch + OpenVINO 同时存在）

使用方法:
    python convert_to_openvino.py --lora_path ./lora_output --output_dir ./openvino_inkwash

注意: 转换后下载到本地，替换 generate.py 中的 model_path
"""

import argparse
import os
import torch
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, required=True,
                        help="LoRA 权重路径")
    parser.add_argument("--base_model", type=str,
                        default="runwayml/stable-diffusion-v1-5",
                        help="基础模型（HF名称或本地路径）")
    parser.add_argument("--output_dir", type=str, default="./openvino_inkwash",
                        help="OpenVINO 模型输出目录")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("模型转换: PyTorch + LoRA → OpenVINO IR 格式")
    print("=" * 60)

    # ============================================================
    # 方案 A: 使用 Optimum Intel 自动转换（推荐）
    # ============================================================
    try:
        from optimum.intel.openvino import OVStableDiffusionPipeline

        print(f"\n📥 加载基础模型: {args.base_model}")
        print(f"🔧 合并 LoRA 权重: {args.lora_path}")

        # 先用普通 pipeline 加载并合并 LoRA
        from diffusers import StableDiffusionPipeline
        pipe_pt = StableDiffusionPipeline.from_pretrained(
            args.base_model,
            torch_dtype=torch.float32,
            safety_checker=None,
        )

        # 加载 LoRA
        if os.path.exists(args.lora_path):
            pipe_pt.unet.load_adapter(args.lora_path)
            # 合并 LoRA 到 UNet 权重中
            pipe_pt.unet = pipe_pt.unet.merge_and_unload()
            print("✅ LoRA 已合并到 UNet")

        # 保存合并后的临时模型
        temp_dir = "./temp_merged_model"
        os.makedirs(temp_dir, exist_ok=True)
        pipe_pt.save_pretrained(temp_dir)
        print(f"💾 临时模型保存到: {temp_dir}")

        # 转换为 OpenVINO
        print("\n🔄 转换为 OpenVINO 格式...")
        ov_pipe = OVStableDiffusionPipeline.from_pretrained(
            temp_dir,
            device="CPU",
            export=True,  # 自动导出为 OpenVINO IR
        )

        # 保存 OpenVINO 模型
        os.makedirs(args.output_dir, exist_ok=True)
        ov_pipe.save_pretrained(args.output_dir)
        print(f"✅ OpenVINO 模型保存到: {args.output_dir}")

        # 清理临时文件
        shutil.rmtree(temp_dir, ignore_errors=True)

    except ImportError as e:
        print(f"\n❌ 缺少依赖: {e}")
        print("\n请安装:")
        print("  pip install optimum-intel[openvino] openvino")

        # ============================================================
        # 方案 B: 先合并 LoRA 保存，手动转换
        # ============================================================
        print("\n" + "=" * 60)
        print("尝试方案 B: 手动合并 LoRA → 保存 → 手动转换")
        print("=" * 60)

        from diffusers import StableDiffusionPipeline

        print(f"\n📥 加载基础模型 + LoRA...")
        pipe = StableDiffusionPipeline.from_pretrained(
            args.base_model,
            torch_dtype=torch.float32,
            safety_checker=None,
        )

        if os.path.exists(args.lora_path):
            pipe.unet.load_adapter(args.lora_path)
            pipe.unet = pipe.unet.merge_and_unload()
            print("✅ LoRA 已合并")

        # 保存合并后的 diffusers 格式模型
        merged_dir = os.path.join(args.output_dir, "diffusers_merged")
        os.makedirs(merged_dir, exist_ok=True)
        pipe.save_pretrained(merged_dir)
        print(f"💾 合并模型保存到: {merged_dir}")

        print(f"\n📋 手动转换步骤:")
        print(f"   1. pip install optimum-intel[openvino]")
        print(f"   2. 运行:")
        print(f'      optimum-cli export openvino \\')
        print(f'        --model "{merged_dir}" \\')
        print(f'        --task stable-diffusion \\')
        print(f'        "{args.output_dir}"')


if __name__ == "__main__":
    main()
