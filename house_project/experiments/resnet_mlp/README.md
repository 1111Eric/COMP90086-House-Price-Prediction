# ResNet 特征：Ridge 与小型 MLP 比较

实验已于2026-10-08完成。Ridge OOF MSE=119566.596431；预先固定的MLP主种子90086为122824.027421，MSE增加2.72%。三个种子均未超过Ridge。本次保留Ridge作为ResNet特征上的优先回归器。

结果、结论边界和误差分析见 EXPERIMENT_REPORT.md；审查证据见 REVIEW.md；首轮运行前方案见 PROTOCOL.md，后续正则区间修订见 REGULARIZATION_CHECK_PROTOCOL.md；首轮独立说明保留在 INITIAL_RESULTS.md。用户于2026-10-08明确确认允许AI辅助，本次据此完成实现、运行及核对；此前项目文档中的“未确认”属于历史状态。本实验不修改既有共享文档。

## 环境

从 COMP90086_Project 根目录运行。使用Python3.13，本次实际环境为macOS arm64。创建隔离环境：

```sh
python3.13 -m venv house_project/experiments/resnet_mlp/.venv
house_project/experiments/resnet_mlp/.venv/bin/python -m pip install -r house_project/experiments/resnet_mlp/requirements.txt
```

本次实际运行的环境位于根目录 .venv-mlp（本地保留，不上传Git）。以上安装路径不依赖该本机环境。精确运行包版本及Python/平台信息分别保存在结果 installed_requirements.txt 和 environment.json。

## 输入与输出

必须从团队私有交接获取 results/resnet50_train.npy，并与Git中的 resnet50_train_ids.csv 一同使用。其余输入为 results/folds.csv、ridge_oof.csv、ridge_fold_results.csv、ridge_summary.json。不需要测试特征，不下载预训练权重、不重新提取图片特征。输入路径均相对于 mlp_regression.py。

正式扩展检查结果位于 house_project/results/resnet_mlp/run_20261008_regularization_check/；首轮结果位于 run_20261008/。两轮OOF完全一致。新运行默认拒绝覆盖已有目录，使用新的输出目录：

```sh
house_project/experiments/resnet_mlp/.venv/bin/python house_project/mlp_regression.py --check-only
house_project/experiments/resnet_mlp/.venv/bin/python house_project/experiments/resnet_mlp/test_protocol.py
house_project/experiments/resnet_mlp/.venv/bin/python house_project/mlp_regression.py --config "$PWD/house_project/experiments/resnet_mlp/config_regularization_check.json" --output house_project/results/resnet_mlp/reproduction
house_project/experiments/resnet_mlp/.venv/bin/python house_project/experiments/resnet_mlp/verify_run.py house_project/results/resnet_mlp/reproduction --repeat-one-fit
house_project/experiments/resnet_mlp/.venv/bin/python house_project/experiments/resnet_mlp/plot_results.py house_project/results/resnet_mlp/reproduction
```

上面verify命令输出JSON到终端；两轮运行均已保存 verification.json。扩展检查拟合120个内层模型、15个外层模型，单线程CPU实测148.68秒；首轮60个内层、15个外层实测65.92秒（包括训练、保存、分析，不含安装和绘图），训练特征约65.5MB。保守建议至少1GB可用内存；未测量峰值内存，其他机器耗时可能不同。

输出包括：逐轮 learning_curves.csv；内层划分/结果/选参；三个种子 OOF 和逐折结果；配对误差、价格区间统计、确定性排序案例；summary.json、环境、日志和图表。checkpoints/ 下保存15个外层模型，Git排除权重和绘图缓存。本次所有模型读取一致性检查通过；队友克隆后若需要verify完整运行，须另取这些模型，或自行复现生成。

验证图片面板需原数据ZIP，可通过以下命令生成：

```sh
house_project/experiments/resnet_mlp/.venv/bin/python house_project/experiments/resnet_mlp/plot_results.py house_project/results/resnet_mlp/reproduction --image-panels
```

该选项只读取带真实标签的训练/验证图片；JPG面板被Git忽略，不上传原图片。统计图PDF保留在实验结果中。

## 协作

分支 zihao/resnet-mlp 只新增 mlp_regression.py、experiments/resnet_mlp/ 和 results/resnet_mlp/；不改原 Ridge/audit 代码、folds、特征、旧结果、根README、共享依赖或共享状态文档。Yijie可在独立文件及结果目录开发DINOv2；合并此分支不会主动修改其文件。

本次完成的是ResNet特征上的回归器比较，不是DINOv2+MLP、全数据最终训练或Kaggle提交。若最终选择DINOv2特征，再决定是否复用此协议补充比较。
