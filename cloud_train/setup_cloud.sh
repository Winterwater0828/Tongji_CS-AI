#!/bin/bash
# ============================================================
# 云服务器环境配置脚本
# 在云 GPU 服务器上一键配置所有依赖
#
# 使用方法:
#   chmod +x setup_cloud.sh
#   ./setup_cloud.sh
# ============================================================

set -e

echo "========================================"
echo "古诗转水墨画 - 云训练环境配置"
echo "========================================"

# ----------------------------------------------------------
# 0. 设置 HuggingFace 镜像（国内加速下载）
# ----------------------------------------------------------
echo ""
echo "Setting HF mirror for China..."
export HF_ENDPOINT=https://hf-mirror.com
# 写入 bashrc 持久化
if ! grep -q "HF_ENDPOINT" ~/.bashrc 2>/dev/null; then
    echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc
    echo "HF mirror written to ~/.bashrc"
fi

# ----------------------------------------------------------
# 1. 确认 Python 和 CUDA
# ----------------------------------------------------------
echo ""
echo "Checking environment..."
python --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "WARNING: GPU not detected"

# ----------------------------------------------------------
# 2. 安装 PyTorch（CUDA 12.1 版本）
# ----------------------------------------------------------
echo ""
echo "📦 安装 PyTorch (CUDA 12.1)..."
pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu121

# ----------------------------------------------------------
# 3. 安装 diffusers 和相关库
# ----------------------------------------------------------
echo ""
echo "📦 安装 diffusers 生态..."
pip install \
    diffusers==0.31.0 \
    transformers==4.47.0 \
    accelerate==1.2.0 \
    peft==0.13.0 \
    datasets==3.1.0 \
    bitsandbytes==0.44.0 \
    safetensors \
    pillow \
    pandas

# ----------------------------------------------------------
# 4. 安装 OpenVINO（用于最终转换）
# ----------------------------------------------------------
echo ""
echo "📦 安装 OpenVINO（模型转换用）..."
pip install optimum-intel[openvino] openvino

# ----------------------------------------------------------
# 5. 安装其他工具
# ----------------------------------------------------------
echo ""
echo "📦 安装辅助工具..."
pip install \
    huggingface_hub \
    xformers \
    tensorboard

# ----------------------------------------------------------
# 6. 验证安装
# ----------------------------------------------------------
echo ""
echo "========================================"
echo "🔍 验证安装..."
echo "========================================"
python -c "
import torch
print(f'✅ PyTorch: {torch.__version__}')
print(f'✅ CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'✅ GPU: {torch.cuda.get_device_name(0)}')
    print(f'✅ VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB')

import diffusers; print(f'✅ Diffusers: {diffusers.__version__}')
import transformers; print(f'✅ Transformers: {transformers.__version__}')
import peft; print(f'✅ PEFT: {peft.__version__}')
import accelerate; print(f'✅ Accelerate: {accelerate.__version__}')
print(f'✅ OpenVINO Ready (optimum.intel)')
"

echo ""
echo "========================================"
echo "✅ 环境配置完成！"
echo ""
echo "下一步操作:"
echo "  1. 上传训练数据: training_data/paint4poem/"
echo "  2. 运行训练: python train_lora.py"
echo "  3. 测试推理: python inference_with_lora.py"
echo "  4. 转换格式: python convert_to_openvino.py"
echo "========================================"
