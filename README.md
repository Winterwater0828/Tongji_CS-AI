#古诗转水墨画 — 基于 Stable Diffusion 的文生图实验

> 输入一句古诗词，生成一幅中国传统水墨画。

本项目基于 **Stable Diffusion v1.5**，通过 **LoRA / UNet 微调** 让模型学习中国水墨画风格，支持在 **CPU（OpenVINO）** 上高效推理，也可在 **云端 GPU** 上训练和推理。

---

## 📁 项目结构

```
sd_cpu_project/
├── generate.py                  # 本地 CPU 推理（OpenVINO 加速）
├── prepare_dataset.py           # 准备 Paint4Poem + HumanArt 训练数据
├── prepare_poem_dataset.py      # 用古诗原文作 Prompt 的数据集准备
├── prepare_sketch_dataset.py    # 素描风格数据集准备（对比实验）
│
├── cloud_train/                 # ☁️ 云端 GPU 训练与推理脚本
│   ├── setup_cloud.sh           #   云环境一键配置脚本
│   ├── train_lora.py            #   LoRA 微调训练（水墨画风格）
│   ├── train_lora_poem.py       #   LoRA 诗句→水墨画直接映射训练
│   ├── train_unet.py            #   UNet 常规微调训练
│   ├── infer_poem.py            #   诗句→水墨画推理
│   ├── inference_with_lora.py   #   加载 LoRA 权重的通用推理脚本
│   ├── gen_demo.py              #   演示生成（柳外轻雷池上雨）
│   ├── gen_demo_v2.py           #   多诗句 LoRA vs 原始SD 对比
│   ├── convert_to_openvino.py   #   模型转换为 OpenVINO 格式
│   ├── param_tuning.py          #   扩散步数 & 引导强度参数调优
│   ├── compare_models.py        #   原始SD vs UNet微调 vs LoRA微调 对比
│   ├── compare_ranks.py         #   LoRA Rank (r=8/16/32) 对比
│   └── final_comparison.py      #   5首古诗 × 3种模型 最终对比
│
├── param_tuning/                # 参数调优实验结果图
├── rank_comparison/             # LoRA Rank 对比结果图
├── comparison_results/          # 三种模型对比实验结果图
├── comparison_sketch/           # 水墨画 vs 素描风格对比图
├── training_data/               # 训练数据集目录
├── models/                      # 模型文件目录（.gitignore 忽略）
│
├── watercolor_*.png             # 本地生成的水墨画示例
├── 实验报告-古诗转水墨画（sd模型训练）.pdf
└── 大模型模块：古诗转水墨画.pdf
```

---

## 🚀 快速开始

### 环境要求

| 场景 | 硬件 | 依赖 |
|------|------|------|
| 本地 CPU 推理 | CPU（推荐 4 核+） | OpenVINO + Optimum Intel |
| 云端 GPU 训练 | NVIDIA GPU（≥8GB 显存） | PyTorch + Diffusers + PEFT |

### 1. 本地 CPU 推理

```bash
# 安装依赖
pip install optimum-intel[openvino] openvino torch

# 下载 OpenVINO 格式模型到 models/ 目录
# 支持: sd-v1-5-int8-ov 或 dreamshaper-8-lcm-openvino

# 修改 generate.py 中的 prompt，然后运行
python generate.py
```

### 2. 云端 GPU 训练

```bash
# 一键配置环境
cd cloud_train
chmod +x setup_cloud.sh
./setup_cloud.sh

# 准备训练数据（先在本地运行）
python prepare_dataset.py

# 将 training_data/ 上传到云服务器，然后训练
python train_lora.py --data_dir ./training_data/paint4poem --output_dir ./lora_output

# 推理测试
python inference_with_lora.py --lora_path ./lora_output --prompt "山有木兮木有枝 心悦君兮君不知"
```

---

## 🧪 实验设计

### 训练策略

| 方法 | 脚本 | 说明 |
|------|------|------|
| **LoRA 微调** | `train_lora.py` | 低秩适配，仅训练 ~1% 参数，显存友好 |
| **UNet 微调** | `train_unet.py` | 冻结 VAE/Text Encoder，部分微调 UNet attention 层 |
| **诗句直映** | `train_lora_poem.py` | 用中文诗句原文作 Prompt，让 LoRA 学会诗句→水墨画映射 |

### 实验对比

- **模型对比**：原始 SD1.5 vs UNet 微调 vs LoRA 微调 — 同一组 Prompt 生成结果对比
- **参数调优**：扩散步数（10/15/20/25/30）& 引导强度（3/5/7.5/10/15）的最优组合
- **Rank 对比**：LoRA Rank r=8 vs r=16 vs r=32 的效果与参数量权衡
- **风格对比**：水墨画 vs 素描风格（`comparison_sketch/`）

### 数据集

- **Paint4Poem**：古诗配图数据集，提供诗句文本与对应中国画图片
- **HumanArt**：非写实风格数据集（cartoon / sketch / digital_art / kids_drawing），辅助风格化训练

---

## 📊 关键参数

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `num_inference_steps` | 25 | 扩散步数，越高细节越丰富但更慢 |
| `guidance_scale` | 7.5 | 引导强度，过高会产生伪影 |
| `lora_rank` | 16 | LoRA 秩，越大模型容量越大 |
| `learning_rate` | 1e-4 | LoRA 训练学习率 |
| `resolution` | 512×512 | 生成图片分辨率 |

---

## 🖼️ 生成示例

| 诗句 | 风格 |
|------|------|
| 山有木兮木有枝，心悦君兮君不知 | 水墨画 |
| 孤舟蓑笠翁，独钓寒江雪 | 水墨画 |
| 明月松间照，清泉石上流 | 水墨画 |
| 柳外轻雷池上雨，雨声滴碎荷声 | 水墨画 |
| 小荷才露尖尖角，早有蜻蜓立上头 | 水墨画 |

---

## 🔧 技术栈

- **Stable Diffusion v1.5** — 基础文生图模型
- **LoRA (PEFT)** — 低秩适配高效微调
- **Diffusers (HuggingFace)** — 模型加载与训练框架
- **OpenVINO** — Intel CPU 推理加速
- **Optimum Intel** — HuggingFace ↔ OpenVINO 桥梁
- **PyTorch + CUDA** — GPU 训练

---

## 📄 许可证

本项目仅用于学习和研究目的。

---

## 👤 作者

Winterwater0828

---

*报告详见 `古诗转水墨画（sd模型训练）.pdf`*
