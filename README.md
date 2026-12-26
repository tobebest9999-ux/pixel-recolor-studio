# Pixel Recolor Studio · 游戏像素角色局部换色与拆层工作台

一款面向 2D 像素游戏美术的**本地交互式部件分割与局部换色工具**。基于冻结的 **DINOv2-S/14** 视觉编码器与多专家纹理融合网络（**v8 + v9 局部补正**），支持点选角色部件、滚轮切换多粒度候选、逐像素防串色修边、多种换色模式与透明图层/精灵表跨帧导出。

> 所有推理均在本机运行（支持 CPU 与 CUDA），无需联网调用外部视觉 API；选区外像素与原图透明通道（Alpha）逐像素严格保真。

![Pixel Recolor Studio Demo](docs/assets/demo-recolor.png)

---

## 核心特性

- **极简点击分割（v8 纹理融合 + v9 局部补正）**：
  - 在透明背景 PNG 角色部件上点击即可生成贴边选区；首点后支持滚轮切换不同粒度的候选区域。
  - 左击加选、右键减选，内置连通性、距离约束、手工笔画锁与已存图层保护，避免误改已完成区域。
- **高分辨率原图修边与导出**：
  - 工作台支持 **64×64 至 1280×1280** 正方形 PNG（透明或纯白背景），在 64×64 工作网格完成交互后，自动映射回原图尺寸并提供逐像素修边与透明部件导出。
- **丰富的像素友好型换色模式**：
  - **相对明暗（Relative）**：支持纯白/浅灰高光面板自然着色并保留明暗阶梯；
  - **调色板映射（Palette）**：限制色阶数（2–16 阶），保持像素画质感；
  - **经典亮度（Classic）** 与 **纯色替换（Flat）**，可选保护暗边/高光。
- **多图层工程与精灵表跨帧传播**：
  - 支持最多 32 层独立部件管理，导出带完整状态的 `.zip` 工程文件以便下次继续编辑；
  - 支持精灵表（Sprite Sheet）颜色传播与跨帧边缘补齐。
- **零重型依赖的轻量推理**：
  - 纯 PyTorch 实现的 `LocalDinoV2` 直接读取官方 `safetensors` 权重，不依赖 `transformers` 等重型推理框架。

---

## 快速开始

### 1. 环境准备（Python 3.11+）

```bash
git clone https://github.com/tobebest9999-ux/pixel-recolor-studio.git
cd pixel-recolor-studio

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
```

安装依赖（默认 CPU 版 PyTorch；如有 NVIDIA 显卡可按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装 CUDA 版）：

```bash
python -m pip install -r requirements.txt
```

### 2. 下载官方 DINOv2-S/14 预训练权重（约 84 MB，仅首次需要）

仓库已随附全部自训练部署权重（约 10 MB），只需运行一次脚本下载并校验 Meta 官方 `facebook/dinov2-small` 权重：

```bash
python download_models.py
# 如需使用国内镜像，可指定：
# python download_models.py --source mirror
```

### 3. 启动工作台

- **推荐入口 · 新版像素工作台**（多粒度候选、防串色、细节模式、原图修边、精灵表传播）：
  ```bash
  python studio_app.py
  ```
  Windows 也可直接双击 `start-studio.cmd`（若未下载 DINOv2 会自动拉取）。

- **经典多图层工作台**（64×64 多图层与 `.zip` 工程导入导出，端口 `7862`）：
  ```bash
  python click_app.py
  ```

- **自动四层拆层入口**（一键将正面站姿像素角色自动拆分为头发 / 上衣 / 鞋履 / 其余部位，端口 `7860`）：
  ```bash
  python app.py
  ```

---

## 模型架构与基准摘要

系统采用 **冻结 DINOv2-S/14 语义特征 + 原始 RGBA 细节路径** 的双流设计，并经过多轮迭代与消融验证（详见 [架构与评测说明](docs/architecture-and-evaluation.md)）：

1. **多专家融合（v7 / v8）**：融合多风格 ClickUNet 专家与细节网络，引入调色板分布感知与纹理权重自适应；
2. **局部纠错头（v9）**：针对高纹理区域截取以点击为中心的 37×37 局部窗口进行概率补正，并结合连通域生长与已确认像素保护；
3. **细节模式（448 分辨率特征）**：在工具栏可选开启，将编码器输入从 224 提升至 448 再做 2×2 池化对齐解码器，适合复杂服装尝试。

在 285 个混合评测目标（涵盖公开分层、LPC、行走帧、新作者与跨画风样本）上的离线回放对比：

| 模型版本 | 首点平均 IoU | 第 3 点平均 IoU | 3 点内达 80% | 第 3 点退步次数 |
| --- | ---: | ---: | ---: | ---: |
| v3 增强版 | 69.78% | 76.82% | 150 / 285 | 23 |
| v5 日式像素版 | 70.79% | 78.96% | 160 / 285 | 19 |
| v6 上衣版 | 72.34% | 79.98% | 168 / 285 | 28 |
| v7 智能融合 | 94.03% | 96.95% | 272 / 285 | 1 |
| **v8 纹理融合（默认）** | **94.10%** | **96.98%** | **271 / 285** | **1** |

> 注：评测指标包含较易按调色板区分的合成分层样本，复杂手绘跨画风角色仍建议结合“防串色 / 细节模式 / 逐像素画笔”交互微调。

---

## 目录结构

```text
pixel-recolor-studio/
├── studio_app.py             # 新版像素工作台入口（推荐）
├── click_app.py              # 点击分割与多图层 Flask 服务
├── app.py                    # 自动四层语义拆层独立入口
├── download_models.py        # 官方 DINOv2-S/14 权重下载与 SHA-256 校验脚本
├── pixel_layers/             # 核心模型与推理引擎（LocalDinoV2 / ClickUNet / Fusion / Repair / Tint / Sheets）
├── web/                      # 前端工作台界面（原生 HTML / CSS / JS）
├── artifacts/                # 轻量自训练部署权重（v2~v9 与自动拆层权重，共约 10 MB）
├── samples/                  # 纯程序生成的原创 64×64 演示角色（零第三方版权依赖）
├── tests/                    # 单元测试（选区保护、局部补正、工程 ZIP 往返、换色与原图投影）
├── docs/                     # 技术架构说明与演示图
└── requirements.txt
```

---

## 运行测试

```bash
python -m unittest discover -s tests -v
```

> 若未下载 `artifacts/dinov2-small.safetensors`，离线单测会自动执行并跳过依赖真实 DINOv2 权重的实时推理用例；下载完成后全部用例均可运行。

---

## 许可与致谢

- 本仓库源代码与程序生成示例图采用 [MIT License](LICENSE) 开源。
- 视觉特征编码器依赖 Meta AI 发布的 [DINOv2 (`facebook/dinov2-small`)](https://github.com/facebookresearch/dinov2)（Apache-2.0），通过 `download_models.py` 按需获取，不包含在 Git 仓库历史中。
- 交互式点击分割设计与局部细化思路参考 [U-Net](https://arxiv.org/abs/1505.04597)、[DINOv2](https://arxiv.org/abs/2304.07193)、[FocalClick](https://openaccess.thecvf.com/content/CVPR2022/html/Chen_FocalClick_Towards_Practical_Interactive_Image_Segmentation_CVPR_2022_paper.html) 及 [Scaling on Scales](https://github.com/bfshi/scaling_on_scales)。
