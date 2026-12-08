# ProStat-FIR 核心程序（本地发布准备稿）

[English](README.md) · [数据格式](docs/DATA_FORMATS.md) ·
[实现说明](docs/IMPLEMENTATION.md) · [来源与授权](THIRD_PARTY_NOTICES.md)

本目录独立整理五个数据集上的 Baseline、Proto-CAM、Baseline＋StatA、
Proto-CAM＋StatA，以及 FineFashion-Core→FineFashion-130K 冻结迁移评测。
保留各数据集实际使用的网络、损失、初始化、训练阶段、BN/EMA 与评价定义，
通过独立进程隔离后端。In-Shop 对 Category、迁移对 Core 的代码依赖均已收进本目录。

**复现口径：**仅提供规范训练、验证选择和测试流程，不附带历史测试端调参配置或搜索程序。
部分历史后验配置对应的论文数值不由本流程逐项复现；结果必须由当前权重和评价器实际测量，
不会复制历史汇总数字。本次只做合成数据与 CPU 轻量检查，未重跑完整实验。

## 环境

验证基线为 Python 3.10、PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、
Transformers 4.57.6、NumPy 2.2.5、Pillow 11.3.0。按硬件选择匹配的 PyTorch 轮子，
建议使用独立环境；本次整理没有安装或升级原环境依赖。

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python run.py --help
```

不提供预训练权重。首次运行由用户自行获取 ImageNet ResNet-50 与通用 CLIP 文本权重，
缓存写入指定输出目录的 `cache/`。离线运行需预先准备对应缓存。
`--no-pretrained` 仅供随机初始化调试，不能视为 ImageNet 实验；In-Shop 正式入口拒绝该选项。

## 统一入口

在本目录运行，所有示例路径都需要自行替换；数据、源码、源运行目录与输出目录必须相互隔离。

```bash
python run.py --dataset core --data-root /datasets/FineFashion-Core --output-dir /runs/core --stage prepare --device cpu
python run.py --dataset core --data-root /datasets/FineFashion-Core --output-dir /runs/core --stage train --device cuda:0 --reuse
python run.py --dataset core --data-root /datasets/FineFashion-Core --output-dir /runs/core --stage evaluate --device cuda:0 --reuse
```

其他数据集将 `--dataset` 改为 `cap`、`inshop`、`aircraft`、`cub`，提供对应数据目录。
可用 `--stage all` 连续完成准备、训练和评测。

- `prepare`：构建内容与划分清单，会读取、哈希图片，不训练。
- `train`：按原配方训练两个源模型，并在适用后端冻结验证选择。
- `evaluate`：必须已有合格权重，不会在缺失权重时自动训练。Core 在此阶段先用验证集冻结 StatA，再生成测试输出。
- `--check-only`：只检查目录与标注布局，不扫描全量图片、不训练或推理。
- `--reuse`：只接受身份兼容的已有资产。已完成模型及后端原有恢复能力可复用，不承诺所有后端支持批中断点恢复。

固定 seed 42、20轮、每任务每轮5,000个三元组、128维描述子。CAP 是六个独立网络，
从完成的 Baseline 继续微调20轮，再由验证集在第5/10/15/20轮选择一个共享轮次。
In-Shop/CUB 同样保留其原来的 Baseline warm-start；Aircraft/CUB 通过独立开发模型
冻结验证选择。Core/Aircraft 保留原紧致项，其他协议不擅自加入。

Core/CAP 默认物理 batch 32，In-Shop 默认 microbatch 8，Aircraft/CUB 默认 microbatch 4，
有效三元组 batch 32。显式更改 `--micro-batch-size` 会改变身份，并可能影响 BN 与批内对比范围，
不宣称数学等价。`--low-memory` 仅用于已有 CAP/CUB 激活检查点实现，不暗中缩小物理 batch。
阶段间请保持执行设置一致。

## 跨规模迁移

先完成本发布流程的 Core 评测，生成 `core_transfer_assets.json`，再运行：

```bash
python run.py --dataset transfer --data-root /datasets/FineFashion-130K --core-root /datasets/FineFashion-Core --source-run /runs/core --output-dir /runs/transfer --stage prepare --device cpu --reuse
python run.py --dataset transfer --data-root /datasets/FineFashion-130K --core-root /datasets/FineFashion-Core --source-run /runs/core --output-dir /runs/transfer --stage evaluate --device cuda:0 --reuse
```

迁移拒绝训练阶段，只读加载用户指定 Core 运行的权重、提示、训练统计及验证配置并校验身份。
排除 Core 所有划分的重合内容，拒绝同任务标签冲突，去除重复计权，再确定性构建测试与
query/gallery。共享84类主结果与13个未见类审计分别保存，不混算。私有数据版本计数不符时明确报错。

## 输出与指标

输出只写入 `--output-dir`：运行身份、生成的 `manifests/`、新权重 `checkpoints/`、
缓存及冻结配置 `artifacts/`、运行日志 `logs/`、实测汇总和 CSV `results/`。
Core/迁移保留总体及六任务检索指标；CAP 保留六任务分类与检索；In-Shop 保留总体与三种衣型检索；
Aircraft 保留分类及辅助检索；CUB 保留七项标准指标。Core/In-Shop 不新增无定义的分类准确率。
所有检索仅用描述子余弦相似度，不用原型或 StatA 后验评分。

复用会校验代码、配方、数据清单、源权重及相关冻结配置，发现漂移即报错。生成清单中保留本地绝对路径，
数据迁移后应新建运行重新准备，不静默修改旧权重身份。只加载可信本地 PyTorch 检查点。
Core 还会核对对应的第20轮最新检查点，确保较早的最佳验证权重来自已完成全部训练预算的运行。

## 轻量检查

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests
python tools/synthetic_checks.py --all
```

覆盖实际后端 CPU 前向/反向、原型梯度与任务掩码、两种度量加权、StatA 无标签输入与零残差、
手算检索指标、目录检查、隔离导入和错误复用拒绝。临时合成数据不替代正式数据集协议检查。

## 发布状态

不包含真实图片、权重、原始 manifest、特征缓存、预测结果、历史日志、可视化、其他模型及对照框架。
没有压缩包或上传行为。原始 MCL-FIR 根许可证尚待确认，本目录是本地发布准备稿，
没有擅自指定 MIT/Apache 许可。正式公开前需确认派生代码及第三方数据/模型的许可范围；
未编造作者名单、公开仓库或权重下载链接。
