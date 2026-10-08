# Zihao：MLP 比较交接状态

2026-10-08，分支 zihao/resnet-mlp。

已完成ResNet特征上的嵌套五折Ridge/MLP比较：首轮60个内层、15个外层模型；根据内层正则搜索触及上界，扩展为120个内层、15个外层模型。三个固定种子OOF及逐折结果、学习曲线、模型、环境、输入/代码哈希、运行日志、错误分析和审查记录均已保存。

结论：Ridge MSE119566.596431；MLP主结果122824.027421，比Ridge差2.7244%；另两种子也较差。扩展后五折选参仍为alpha100，三个种子OOF与首轮完全一致。当前ResNet特征保留Ridge。

核对：四项协议测试通过；全部15模型恢复预测一致；每个模型的训练标准化统计复核通过；第0折主种子从特征重训通过；原输入哈希未变。检查的范围和局限详见REVIEW.md，不把程序自查等同于Yijie独立复核。

本分支只新增三个路径：house_project/mlp_regression.py、house_project/experiments/resnet_mlp/、house_project/results/resnet_mlp/。原README、依赖、状态文档、Ridge代码、folds、特征和既有评价结果不变；没有修改Yijie职责。模型、训练特征及本地图片面板被Git排除，另行私下共享或复现生成。

Yijie接手：先独立复核原18对候选，再完成DINOv2+Ridge；可读取本实验选参/OOF/误差表比较，但不要覆盖原folds，也不要把未完成的DINOv2+MLP记为完成。若DINOv2成为最终特征，双方再决定是否补充对应MLP比较。

Zihao后续：把真实方法与结果整合进最终报告；维护复现说明；参与最终模型/预测核对。最终模型、测试预测、报告PDF、Kaggle/Canvas及个人评价尚未完成，不属于本实验交付。
