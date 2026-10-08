# COMP90086 房价预测：已有成果与复现说明

## 2026-10-08：DINOv2 实验完成

新增 `dinov2_smoke.py`、`dinov2_extract.py` 和 `dinov2_ridge.py`。已缓存训练/测试图片的 768 维 CLS 特征，并沿用固定五折、内部三折分组调参和原价 MSE 完成 Ridge 评价。DINOv2 OOF MSE 为 **93953.761616**，较历史 ResNet50 OOF 低 **21.42%**；五折均选择 alpha=1000。

完整运行步骤、实际环境版本和结果边界见 [DINOv2 实验说明](experiments/dinov2/README.md)。CSV/JSON 位于 `results/dinov2/`；NPY 特征、原数据、模型缓存和虚拟环境遵循仓库规则，不进入 Git。以下内容保留为 2026-10-07 的 ResNet 交接快照。

本次（2026-10-07）只整理文件、修正数据路径、核对既有成果，不运行新实验。详见 PROJECT_STATUS.md 和 results/handover_verification.json。原 README 和原代码完整保存在 ../backups/COMP90086_phase1_results.zip。

## 目录与输入

```text
COMP90086_Project/
├── docs/       官方 PDF、已填写的 Project Plan DOCX、要求映射
├── data/       comp-90086-2026.zip（保留原包，无需解压）
├── backups/    COMP90086_phase1_results.zip（未改动）
└── house_project/
    ├── audit.py
    ├── resnet_ridge.py
    ├── verify_existing.py
    ├── README.md
    ├── DATA_REPORT.md
    ├── PROJECT_STATUS.md
    ├── requirements.txt
    ├── environment_versions.json
    └── results/
```

脚本基于自身位置读取 ../data/comp-90086-2026.zip，不依赖运行时工作目录，也不使用本机绝对路径。ZIP 内路径为 house_dataset/train.csv、test.csv、sample_solution.csv 和 train/、test/ 图片目录。

## 当前可运行的轻量核对（不训练、不下载、不写已有成果）

从 house_project 目录运行：

```sh
python3 verify_existing.py
```

仅使用 Python 标准库，核对压缩包 CRC、CSV/图片文件名、标签、五折、候选分组、特征形状/有限值/ID 顺序、保存的 OOF 和逐折 MSE、成果备份一致性以及代码语法。输出 JSON；不重新解码图片、不独立视觉复核，也不证明训练已复现。特征约 90 MB，检查内存需求为数百 MB 以内；未测量训练耗时或峰值内存。

## 历史实验环境与未来复现（本次未执行）

requirements.txt 与 environment_versions.json 是原成果记录，未经本机安装验证；原记录未提供 Python 版本、硬件、权重文件校验值和完整运行日志。当前本机 Python 缺少 numpy/pandas 等依赖，不能标为完整复现通过。以下是待验证的安装命令，请在隔离环境中使用；若精确版本不可获取，先记录失败，不静默替换版本：

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

在课程 AI 辅助范围明确、另行开展复现时，建议先复制完整项目目录作为复现副本，以免覆盖本目录的真实成果。历史流程：

1. `python audit.py`：解码全部图片、查重、生成 provisional folds、均值基线和审计结果；会覆盖同名结果，不适合作为普通交接检查。
2. 人工检查 duplicate_candidates.csv 与 duplicate_review.jpg，记录复核人和结论，再接受 provisional folds 为 folds.csv。当前 folds.csv 已存在，必须保留，不重新划分。
3. `python resnet_ridge.py`：ResNet50 IMAGENET1K_V2 冻结特征及嵌套 Ridge 五折评价。已有 NPY 时跳过对应提取，但仍会初始化预训练网络（可能下载权重），且总会重跑 Ridge 并覆盖评价文件。本次禁止执行。

Ridge 脚本目前没有运行时校验缓存 ID 顺序；因此每次缓存使用前必须先通过 verify_existing.py。脚本写出的 ridge_summary.json 也不包含现有记录的降幅和折间标准差字段；重跑会使这些补充字段消失。两点已记录为后续复现改进项，本次只修正数据路径。

## 固定评价协议与已有结果

- seed=90086；固定五折，每折 1600；训练重复组同折。
- 均值预测使用各外层训练折的均值。
- ResNet-50 官方 IMAGENET1K_V2 预处理；缓存 train=(8000,2048)、test=(3000,2048)，float32，必须连同 *_ids.csv 使用。
- Ridge：五折外层、GroupKFold(3) 内层；StandardScaler 和 Ridge 位于同一 Pipeline，内层选 alpha。alpha=1,10,100,1000,10000,100000,1000000。
- 均值基线 OOF MSE=156686.944041；ResNet+Ridge=119566.596431；相对降低 23.69%。价格单位千美元，MSE 单位 (千美元)^2。这些是验证结果，不是 Kaggle 分数。
- pHash 为 63 个非 DC DCT 位，Hamming 距离 ≤4；18 对候选的已有视觉复核仍需 Yijie 独立确认。检测不保证发现不同视角的同一房屋。

## 提交与权限边界

没有最终全训练集模型、测试价格预测文件、最终报告或 Kaggle/Canvas 提交。测试特征不是测试预测。未来代码提交必须排除老师提供的图片及包含图片的原始数据 ZIP，并包含实际预测、代码、README 和复现必需文件。

课程 AI 使用范围仍未确认；本次 AI 辅助为文件整理、代码阅读、路径修正、轻量核对与交接说明。请保留此记录并核实课程对这些辅助、后续编码/研究解释/报告编辑的许可及声明要求，不将沉默当作许可。
