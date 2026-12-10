# FMA-ViT: 裂缝流形注意力视觉Transformer用于裂缝分割

（数据集可在以下地址找到：https://drive.google.com/drive/folders/1NadKDt2BTYOtvr2Scf6fN6w0cKmnkj0P?usp=drive_link ，应将其放入根文件夹中）

<p align="center">
  <img src="figures/fig1_paradigm_evolution.png" width="90%" alt="裂缝检测范式演进"/>
</p>

<p align="center">
  <img src="figures/fig1_architecture_overview.png" width="90%" alt="FMA-ViT 架构"/>
</p>

## 亮点

- **物理启发的注意力机制**：方向投影基、能量门控路由和抑制性输出控制将断裂力学先验直接编码到 Transformer 注意力机制中。
- **最先进的性能**：在 8 个混凝土裂缝基准数据集上平均 F1 = 0.880，超过最佳基线方法 17.0 个百分点。
- **轻量级与实时性**：6.47M 参数，单 GPU 上 76.3 FPS。
- **跨域泛化能力**：无需域适应即可迁移至金属表面缺陷（F1: 0.82--0.89）和沥青路面裂缝（F1: 0.75--0.86）。
- **物理保真度**：在退化条件下所有评估架构中物理保真度指数（PFI = 1.281）最高。

## 结果概览

<p align="center">
  <img src="figures/fig2_performance.png" width="85%" alt="性能概览"/>
</p>

| 方法 | 参数量 | F1 | mIoU | ODS | OIS |
|------|--------|-----|------|-----|-----|
| **FMA-ViT（本文）** | **6.5M** | **0.880 +/- 0.035** | **0.893 +/- 0.024** | **0.891 +/- 0.041** | **0.899 +/- 0.035** |
| CrackFormer-II | 18.1M | 0.710 +/- 0.043 | 0.767 +/- 0.028 | 0.722 +/- 0.054 | 0.719 +/- 0.046 |
| DTrC-Net | 35.2M | 0.708 +/- 0.045 | 0.765 +/- 0.029 | 0.719 +/- 0.054 | 0.715 +/- 0.049 |
| SFIAN | 23.8M | 0.709 +/- 0.043 | 0.766 +/- 0.028 | 0.720 +/- 0.053 | 0.717 +/- 0.047 |
| DeepLabV3+ | 26.7M | 0.707 +/- 0.043 | 0.765 +/- 0.027 | 0.719 +/- 0.051 | 0.718 +/- 0.045 |
| U-Net | 24.4M | 0.705 +/- 0.042 | 0.764 +/- 0.027 | 0.718 +/- 0.050 | 0.717 +/- 0.043 |

*均值 +/- 标准差，基于 8 个数据集和 3 个随机种子。完整结果见表 S14--S17。*

## 仓库结构

```
FMA-ViT/
|-- README.md                    # 英文说明文件
|-- README_CN.md                 # 中文说明文件（本文件）
|-- requirements.txt             # Python 依赖
|-- LICENSE                      # MIT 许可证
|
|-- fma_vit.py                   # FMA-ViT 模型架构（主版本）
|-- fma_vit_v1.py                # V1 架构（旧版）
|-- losses.py                    # 物理信息复合损失函数
|-- dataset.py                   # 数据集加载与增强
|-- baseline_models.py           # VM-UNet、SAM-Adapter、EfficientViT
|-- train.py                     # 训练入口
|-- evaluate.py                  # 评估与指标计算
|
|-- baselines/                   # 基线模型实现
|   |-- unet_wrapper.py          # U-Net
|   |-- deeplabv3p_wrapper.py    # DeepLabV3+
|   |-- segformer_wrapper.py     # SegFormer
|   |-- swinunet_wrapper.py      # Swin-UNet
|   |-- sfian_wrapper.py         # SFIAN
|   |-- crackformer_wrapper.py   # CrackFormer-II
|   +-- dtrcnet_wrapper.py       # DTrC-Net
|
|-- scripts/                     # 实验编排脚本
|   |-- run_benchmarks.sh        # 在全部 8 个基准上训练（3 个种子）
|   |-- run_ablation.py          # 消融实验（A1-A6、B1-B2、C1-C3）
|   |-- run_baselines.py         # 训练全部 10 个基线模型
|   |-- train_cross_domain.py    # 跨域泛化实验
|   |-- generate_synthetic.py    # 合成裂缝生成（Williams 应力场）
|   |-- eval_pfi.py              # 物理保真度指数评估
|   |-- measure_efficiency.py    # FPS / 延迟 / 显存测量
|   +-- generate_skeleton_gt.py  # 骨架真值提取
|
|-- visualization/               # 论文图表复现
|   |-- plot_fig5_ablation.py    # 图 5：消融实验
|   |-- plot_fig6_comparison.py  # 图 6：方法对比
|   |-- plot_fig8_crossdomain.py # 图 8：跨域结果
|   +-- plot_fig9_pfi.py         # 图 9：物理保真度
|
|-- source_data/                 # 原始实验数据（JSON）
|   |-- ablation_raw_data.json   # 消融实验指标
|   |-- comparison_raw_data.json # 基线对比指标
|   +-- crossdomain_raw_data.json# 跨域实验指标
|
|-- figures/                     # 论文图片（来自手稿）
|   |-- fig1_paradigm_evolution.png   # 图 1：裂缝检测范式
|   |-- fig1_architecture_overview.png# 图 1：FMA-ViT 架构
|   |-- fig2_performance.png          # 图 2：性能与效率
|   |-- fig3_qualitative_inference.png# 图 3：定性推理结果
|   |-- fig4_interpretability.png     # 图 4：机理可解释性
|   |-- fig5_ablation_study.png       # 图 5：消融实验
|   |-- fig6_comparison.png           # 图 6：基线对比
|   |-- fig7_qualitative_comparison.png# 图 7：定性对比
|   |-- fig8_crossdomain.png          # 图 8：跨域泛化
|   |-- fig9_pfi.png                  # 图 9：物理保真度
|   |-- figS1_interpretability_extended.png  # 图 S1
|   |-- figS2_comparison_extended.png        # 图 S2
|   |-- figS3_crossdomain_qualitative.png    # 图 S3
|   +-- figS4_pfi_qualitative.png            # 图 S4
|
+-- dataset/                     # 基准数据集
    |-- concrete/                # 8 个混凝土裂缝数据集
    |-- cross_domain/            # 金属 + 沥青数据集
    +-- synthetic/               # 合成验证数据
```

## 安装

### 1. 创建 conda 环境

```bash
conda create -n FMA python=3.10 -y
conda activate FMA
```

### 2. 安装 PyTorch（含 CUDA）

```bash
# CUDA 11.8
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.6
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 在单个数据集上训练 FMA-ViT

```bash
conda activate FMA

python train.py \
    --model tost_crack_v2_small \
    --data_root ./dataset/concrete \
    --subset DeepCrack \
    --epochs 200 \
    --batch_size 4 \
    --lr 1e-4 \
    --img_size 512 \
    --seed 42 \
    --output_dir ./outputs/DeepCrack/seed_42
```

### 评估已训练的模型

```bash
python evaluate.py \
    --ckpt ./outputs/DeepCrack/seed_42/best_model.pth \
    --data_root ./dataset/concrete \
    --subset DeepCrack \
    --save_vis
```

## 复现论文结果

论文中每个结果章节对应具体的代码，以下是逐步指南。

### 第一部分：分割性能（表 S4、图 2）

在全部 8 个基准数据集上以 3 个随机种子训练 FMA-ViT：

```bash
bash scripts/run_benchmarks.sh 0    # GPU 0
```

该脚本在 CFD、CRACK500、cracktree200、crack、DeepCrack、Eugen、Rissbilder 和 Volker 上以种子 42、123、456 训练模型。结果保存至 `./outputs/<数据集>/seed_<种子>/`。

**关键超参数**（所有实验统一）：
- 输入尺寸：512 x 512
- 优化器：AdamW，学习率 = 1e-4，权重衰减 = 0.05
- 学习率调度：CosineAnnealingLR
- 训练轮数：200
- 批大小：4
- 损失权重：alpha = 0.2（Focal）、beta = 0.7（Dice）、gamma = 0.1（边界）

### 第二部分：定性推理（图 3）

<p align="center">
  <img src="figures/fig3_qualitative_inference.png" width="90%" alt="定性推理结果"/>
</p>

8 个数据集上的代表性预测结果。使用 `--save_vis` 参数评估时自动生成可视化。

### 第三部分：机理可解释性（图 4）

<p align="center">
  <img src="figures/fig4_interpretability.png" width="90%" alt="机理可解释性"/>
</p>

FMA-ViT 的中间特征图具有物理可解释含义。FMA 模块的注意力图展示了与裂缝方向一致的方向选择性。

从训练好的模型中提取注意力图，使用评估脚本加 `--save_vis` 参数：

```bash
python evaluate.py \
    --ckpt ./outputs/DeepCrack/seed_42/best_model.pth \
    --data_root ./dataset/concrete \
    --subset DeepCrack \
    --save_vis
```

### 第四部分：消融实验（图 5、表 S5--S13）

消融实验评估了 10 个架构变体，分为三组：

| 组别 | 变体 | 描述 |
|------|------|------|
| **A：注意力** | A1 | 完整 FMA-ViT（基准） |
| | A2 | 去除方向投影基 |
| | A3 | 去除能量门控路由（均匀门控） |
| | A4 | 标准多头自注意力 |
| | A5 | 去除统计注意力加权 |
| | A6 | 去除抑制性输出增益控制 |
| **B：编码器** | B1 | 刚性 16x16 块嵌入（无 CNN 主干） |
| | B2 | 去除跳跃连接 |
| **C：损失函数** | C1 | 仅 Dice 损失 |
| | C2 | 去除 Sobel 加权边界损失 |
| | C3 | 去除多尺度深度监督 |

运行全部消融变体：

```bash
python scripts/run_ablation.py
```

每个变体在全部 8 个数据集上以 3 个种子训练。消融标志通过 `train.py` 的命令行参数控制：

```bash
# 示例：在 DeepCrack 上训练变体 A4（标准 MHSA）
python train.py \
    --model tost_crack_v2_small \
    --ablation A4 \
    --data_root ./dataset/concrete \
    --subset DeepCrack \
    --epochs 200 \
    --seed 42
```

复现图 5：

```bash
python visualization/plot_fig5_ablation.py
# 输出：figures/fig5_ablation_study.[svg|pdf|png|tiff]
```

<p align="center">
  <img src="figures/fig5_ablation_study.png" width="85%" alt="消融实验"/>
</p>

### 第五部分：基线对比（表 1、图 6--7、表 S14--S17）

在相同设置下训练全部 10 个基线方法：

```bash
python scripts/run_baselines.py
```

该脚本在全部 8 个数据集上以 3 个种子训练 U-Net、DeepLabV3+、SegFormer、Swin-UNet、EfficientViT、CrackFormer-II、SFIAN、DTrC-Net、SAM-Adapter 和 VM-UNet。

单独训练某个基线：

```bash
# 示例：在 DeepCrack 上训练 U-Net
python train.py \
    --model unet_crack \
    --data_root ./dataset/concrete \
    --subset DeepCrack \
    --epochs 200 \
    --seed 42
```

可用模型名称：`unet_crack`、`deeplabv3p_crack`、`segformer_crack`、`swinunet_crack`、`efficientvit_crack`、`crackformer_crack`、`sfian_crack`、`dtrcnet_crack`、`sam_crack`、`vmunet_crack`

<p align="center">
  <img src="figures/fig6_comparison.png" width="80%" alt="基线对比"/>
</p>

<p align="center">
  <img src="figures/fig7_qualitative_comparison.png" width="90%" alt="定性对比"/>
</p>

### 第六部分：跨域泛化（表 2、图 8）

在 4 个非混凝土数据集上评估 FMA-ViT，无需域适应：

| 域 | 数据集 | 样本数 |
|----|--------|--------|
| 金属 | Magnetic Tile | 57 |
| 金属 | KolektorSDD2 | 712 |
| 沥青 | EdmCrack600 | 600 |
| 沥青 | GAPs384 | 509 |

```bash
python scripts/train_cross_domain.py \
    --data_root ./dataset/cross_domain \
    --domain metal \
    --dataset KolektorSDD2 \
    --epochs 200 \
    --seed 42
```

<p align="center">
  <img src="figures/fig8_crossdomain.png" width="80%" alt="跨域泛化"/>
</p>

### 第七部分：物理保真度验证（表 3、图 9）

#### 步骤 1：生成合成裂缝

```bash
python scripts/generate_synthetic.py \
    --output_dir ./dataset/synthetic \
    --n_samples 500 \
    --img_size 512
```

基于 Williams 应力场（公式 11）生成合成裂缝图像，包含精确的 1 像素物理中心线和模拟的厚标注。

#### 步骤 2：评估物理保真度指数

```bash
python scripts/eval_pfi.py \
    --ckpt ./outputs/DeepCrack/seed_42/best_model.pth \
    --data_root ./dataset/synthetic \
    --condition standard
```

退化条件（噪声、模糊、对比度降低）：

```bash
python scripts/eval_pfi.py \
    --ckpt ./outputs/DeepCrack/seed_42/best_model.pth \
    --data_root ./dataset/synthetic \
    --condition degraded
```

<p align="center">
  <img src="figures/fig9_pfi.png" width="80%" alt="物理保真度验证"/>
</p>

### 效率测量（图 2c）

测量 FPS、延迟和 GPU 显存：

```bash
python scripts/measure_efficiency.py \
    --model tost_crack_v2_small \
    --img_size 512 \
    --warmup 50 \
    --runs 200
```

## 复现论文图表

所有论文图表均可从 `source_data/` 中的原始实验数据复现：

```bash
# 图 5：消融实验
python visualization/plot_fig5_ablation.py

# 图 6：方法对比
python visualization/plot_fig6_comparison.py

# 图 8：跨域泛化
python visualization/plot_fig8_crossdomain.py

# 图 9：物理保真度验证
python visualization/plot_fig9_pfi.py
```

输出图表保存至 `figures/`，格式包括 SVG、PDF、PNG 和 TIFF（600 DPI）。

## 模型架构

FMA-ViT（D=192、L=6、H=4、K=4）由三个组件构成：

1. **分形分辨率卷积编码器**：3 阶段多尺度 CNN 主干，保留对发丝裂缝检测至关重要的子块空间细节。

2. **裂缝流形注意力（FMA）模块**：每个模块包含：
   - K=4 个方向投影基（公式 7）
   - 用于选择性基激活的能量门控路由器（公式 9）
   - 统计加权注意力（公式 10）
   - 抑制性输出增益控制（公式 12）

3. **带跳跃连接的 U-Net 解码器**：从编码器各阶段恢复空间细节，在每个解码器层级进行深度监督。

**架构规格：**

| 组件 | 参数值 |
|------|--------|
| 嵌入维度（D） | 192 |
| FMA 模块数（L） | 6 |
| 注意力头数（H） | 4 |
| 方向基数（K） | 4 |
| 参数量 | 6.47M |
| FPS（RTX 3090） | 76.3 +/- 0.6 |
| 延迟 | 13.1 +/- 0.1 ms |
| GPU 显存 | 0.27 GB |

## 数据集

`dataset/` 目录包含论文中使用的所有基准数据集：

### 混凝土裂缝基准（8 个数据集）

| 数据集 | 图像数 | 来源 |
|--------|--------|------|
| CFD | 118 | Shi et al. (2016) |
| CRACK500 | 3,191 | Zhang et al. (2016) |
| cracktree200 | 206 | Zou et al. (2012) |
| crack | 22 | Bianchi et al. (2022) |
| DeepCrack | 528 | Liu et al. (2019) |
| Eugen | 55 | Benz & Rodehorst (2022) |
| Rissbilder | 3,744 | Benz & Rodehorst (2022) |
| Volker | 964 | Benz & Rodehorst (2022) |

### 跨域数据集

| 域 | 数据集 | 图像数 |
|----|--------|--------|
| 金属 | Magnetic Tile | 57 |
| 金属 | KolektorSDD2 | 712 |
| 沥青 | EdmCrack600 | 600 |
| 沥青 | GAPs384 | 509 |

## 引用

Waiting

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE)。
