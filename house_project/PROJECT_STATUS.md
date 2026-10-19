# 项目交接状态

## 2026-10-14：原价与自然对数价格的 Ridge 比较完成

固定既有DINOv2翻转平均特征、folds、软件环境、StandardScaler+Ridge和alpha候选，分别按原价及自然对数log(price)训练；对数模型直接exp还原房价，内层三折选alpha与外层五折评价均按原价MSE进行。未使用log1p、逆变换偏差校正或价格裁剪。

原价OOF MSE=**93283.947164**；对数方案=**96563.721671**，高**3.52%**，五折均更差。两种方案的五折均选择alpha=1000，本项Ridge比较保留原价训练。原价重跑复现之前的OOF结果，24份原成果/划分/代码保持不变，指标、ID与内层选择记录已核对。

代码为 `dinov2_log_price.py`，结果独立保存到 `results/dinov2_log_price/`；方法与复现说明见 [experiments/dinov2_log_price/README.md](experiments/dinov2_log_price/README.md)。这不代表最终模型或Kaggle成绩；组员的DINOv2+MLP最终全数据配置/选参规则仍待确认，尚未生成其提交CSV。下一项团队计划为汇总交叉验证、稳定性和错误分析，并由Zihao复核本项结论。

## 2026-10-13：水平翻转特征平均与简单集成已评价

已先验证100张试验，再提取8000张训练图片的水平翻转CLS特征，与原缓存逐元素平均；沿用原DINOv2权重、预处理、ID顺序、folds、软件环境和嵌套Ridge流程完成五折评价。OOF MSE=**93283.947164**，较原93953.761616降低**0.71%**；五折均改善，alpha均为1000。

已评价三个预先固定的50/50预测集成：ResNet+原DINOv2（98171.179032）、ResNet+翻转平均DINOv2（97816.514437）、原DINOv2+翻转平均DINOv2（93441.115097）。均未超过翻转平均DINOv2单模型。MLP具体OOF未提供，本次未纳入集成。

代码为 `dinov2_flip_extract.py`、`dinov2_flip_eval.py`；新特征和结果位于独立的 `results/dinov2_flip_avg/`。特征平均、OOF分数、固定集成公式、文件校验值及14份原成果保持不变均已验证。运行和结果说明见 [experiments/dinov2_flip_avg/README.md](experiments/dinov2_flip_avg/README.md)。下一项计划为原价与对数价格比较；最终模型与测试预测待后续完成。

## 2026-10-08：Yijie 的 DINOv2 任务完成

已完成计划中的“Implement and cache DINOv2 features; evaluate Ridge regression using the same validation protocol.” 技术部分：三份DINOv2脚本、训练/测试特征缓存、图片ID和提取元数据，以及相同五折/内部三折协议下的Ridge OOF评价。

OOF MSE=93953.761616；五折均选alpha=1000；较历史ResNet+Ridge降低21.42%。已有结果通过ID/分组/有限值/校验值检查；完整复现说明见 [experiments/dinov2/README.md](experiments/dinov2/README.md)。原计划中的MLP、翻转平均、集成、对数价格和错误分析仍为本分支之外的后续工作；组员的MLP工作位于其独立分支，未在此合并。DINOv3尚未开展。

用户最新说明组队、注册、签署计划和均值基线Kaggle提交已完成；本次未读取LMS/Kaggle回执。最终模型、测试预测和最终报告不属于本次提交。下方保留2026-10-07的交接快照，其当时的待办/环境记录不代表上述任务的当前状态。

更新：2026-10-07（Australia/Melbourne）。本次只核对已有成果、移动文件、修正两处输入路径、更新交接说明；没有新实验、特征提取、模型训练、队友任务或外部提交。AI 辅助范围尚未从课程材料确认，需双方取得明确规定；本次辅助内容如实保留在此。

## 已有工作与验收

| 项目 | 对应证据 | 状态 / 边界 |
|---|---|---|
| 8000 train、3000 test，标签有限正数 | data 原 ZIP；results/image_inventory.csv、audit_summary.json | 本次验证 CRC、CSV/图片文件名及标签；全部可解码、坏图0来自原审计，本次未再解码 |
| 18 对查重候选、6 对完全重复、11 对跨集 | duplicate_candidates.csv、duplicate_review.jpg | 数量/索引一致；原记录称 Zihao 已视觉复核，Yijie 独立视觉复核未完成 |
| 固定五折，各1600；7995训练组 | folds.csv、folds_provisional.csv | 本次核对同组同折、训练候选两端同组同折、标签及 ID 与原 CSV 一致；两份 folds 相同 |
| 均值 OOF MSE=156686.944041 | mean_baseline_oof.csv、mean_baseline_folds.csv | 从已有预测重算通过；确认每折均值仅来自另四折 |
| ResNet-50 特征，train 8000×2048、test 3000×2048 | resnet50_train/test.npy 与对应 *_ids.csv | float32、有限值、尺寸及行顺序核对通过；15个原结果文件与备份哈希一致 |
| ResNet+Ridge OOF MSE=119566.596431，降低23.6908% | ridge_oof.csv、ridge_fold_results.csv、ridge_summary.json | 总体及各折 MSE 重算通过；代码实现外5/内3分组调参及 Pipeline；本次未重新训练 |
| 原成果完整保留 | backups/COMP90086_phase1_results.zip | CRC通过；原 README、代码及全部原结果可从备份查阅 |
| 路径与语法 | audit.py、resnet_ridge.py、verify_existing.py | 输入改为 ../data/；语法通过，轻量检查实际运行通过；完整训练流程未运行 |
| 复现与训练追溯 | environment_versions.json、requirements.txt | 原版本记录保留；本机缺依赖，安装未验证；缺原 Python/硬件/完整日志/运行成本/权重哈希 |

MSE 单位为 (千美元)^2，以上均为验证成绩，不是测试或 Kaggle 分数。折间样本标准差原记录分别为2438.235801及3455.902964，不代表跨随机种子稳定性已证明。首轮 alpha 上界10000 后扩大至1000000的经历仅有 DATA_REPORT.md 文字，首轮完整结果/日志未发现，不能补造。重复图片不同价格保留原标签。

## 交给 Yijie 的文件与复核清单

建议私下交接完整 COMP90086_Project，保留目录结构；不作为 Canvas 最终代码提交包。最低必要文件：

- docs/ 的官方 PDF、计划 DOCX、REQUIREMENTS_MAP.md；补充未提供的 LMS/AI/竞赛材料。
- data/comp-90086-2026.zip（已有相同原包时无需重复传送或解压）。
- house_project/ 全部代码、README、DATA_REPORT、PROJECT_STATUS、依赖和版本记录。
- results/ 全部15个既有结果及 handover_verification.json：尤其 folds.csv、查重 CSV/JPG、两份特征 NPY及两份 ID CSV、均值/Ridge OOF与逐折结果。
- backups/COMP90086_phase1_results.zip，保留原始证据。

Yijie 应独立查看18对候选并逐对记录判定、复核人/日期；确认重复组同折；独立重算均值/Ridge OOF MSE及特征 ID 顺序。verify_existing.py 是此次 AI 辅助核对工具，运行通过不代替队友独立审查。当前脚本缺缓存 ID 运行时断言，使用缓存前应先核对。若发现不同结论，先记录证据，不改标签或悄悄覆盖 folds。

## 分工与后续比较（计划，均未在本次开始）

保持已填写计划分工，通过微信同步；计划约定周二、周五晚会议及共享记录。没有重新分配任务。

| 负责人 | 下一任务 / 原计划时间 | 受控比较要求 |
|---|---|---|
| Yijie Wang（1393738） | 独立复核；DINOv2 ViT-B/14 特征+Ridge（5–10 Oct） | 更换特征，保持同 folds、价格单位、Ridge调参协议；先明确资源和AI许可 |
| Zihao Luo | Ridge 与小型 MLP 比较（10–15 Oct） | 固定所选特征和外层验证，内层选择参数；记录种子、成本、真实结果 |
| Yijie | 翻转特征平均、简单集成（10–15 Oct）；原价与对数价格（12–16 Oct，Zihao复核） | 分开受控比较；所有学习/校正局限训练折；原价 MSE 选模 |
| 双方 | 汇总稳定性及错误分析（16–19 Oct） | 定量价格分段偏差和验证案例；区分观察证据与解释假设 |
| Zihao / Yijie | 方法与理由 / 实验与错误分析报告（17–21 Oct） | 不把计划方法写作已实现，不使用未知测试标签分析 |
| Yijie主导，Zihao核对 | 最终全数据拟合、测试预测、Kaggle（20–22 Oct） | 选模基于验证；登记模型与提交文件，外部提交由成员操作 |
| Zihao主导，Yijie验证；双方终审 | 复现文件（20–22 Oct）；终审及Canvas（22–23 Oct） | 排除原图片/原ZIP，独立运行，核对IEEE页数和全部文件一致 |

“Zihao 前两项已完成”按此次指示理解为数据/基线研究部分及ResNet+Ridge部分。原计划的数据行还含“submit baseline to Kaggle”，现记录明确未提交；该子项仍未完成。计划首行的队伍注册/许可确认也缺核验证据。研究成果已存在与整行计划/外部手续全部完成必须区分。

## 尚未完成及必要未知信息

- 最终全训练数据模型、Kaggle格式测试预测、最终报告PDF、最终可复现代码包、Kaggle/Canvas提交、自评互评均未完成。
- LMS最新通知、AI许可及声明要求、具体Kaggle日提交限制、截止时区缺失；官方 PDF 截止为2026-10-25 23:59，未注明时区。
- Zihao学号、学生邮箱账户、两人学号队名、Canvas组注册及计划提交回执未核实；不得代为接受规则或签名。
- 原环境能否安装、实际计算资源、训练耗时、首轮搜索完整日志、随机实验稳定性尚未知。不会将这些记为已验证。

## 本次变更记录与再检查

1. 根目录原PDF/DOCX移至docs，数据ZIP移至data，成果ZIP移至backups，house_project整体移动；未知用途的根目录 .DS_Store 保留。
2. audit.py 与 resnet_ridge.py 仅把 ../upload/ 改为 ../data/；不改变标签、folds、模型设置或评价结果。
3. 重写README，新增本状态文件、docs/REQUIREMENTS_MAP.md、verify_existing.py、results/handover_verification.json；DATA_REPORT与原15份结果未改动。
4. 实际运行轻量核对，JSON含校验状态及文件SHA256；未安装依赖或运行耗时实验。若再次核对，在house_project执行 `python3 verify_existing.py`，输出至终端或另存新日志，避免覆盖历史证据。

## Git 同步记录（2026-10-08）

按用户要求，将已有成果同步至指定私人 GitHub 仓库；在 COMP90086_Project 建立独立 Git 仓库，保留父目录原仓库及其提交/远程。新增根 README 和 .gitignore；保留 results CSV/JSON，排除原始数据、图片、备份压缩包、特征、权重、环境、缓存及凭据。被忽略的本地文件不删除。没有新实验；提交与推送结果以 Git 历史和本次交接回复为准。
