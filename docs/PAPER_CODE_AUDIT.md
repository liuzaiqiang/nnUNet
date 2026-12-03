# 论文与代码审计（初步，未验收）

- 审计基线：`d1c069b7adb14dd4dbd373515cc611ab0de1e1e9`，nnU-Net v2.9.0（pyproject.toml）。
- EMCAD 只读参考：`49ad12e699e2b0366a2be9d3d490ed4f9c1f3885`。
- 正式论文：Isensee et al., nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation, Nature Methods 18, 203–211 (2021), DOI: 10.1038/s41592-020-01008-z。https://www.nature.com/articles/s41592-020-01008-z
- 官方仓库：https://github.com/MIC-DKFZ/nnUNet 。当前是后续 v2 工程，不等同于 2021 年原始发布代码；补充材料未完整审阅。
- 完整树 438 项，279 个 Python 文件，原树无根目录 sh/。本次不声称逐行全部审计。
- 原生 Trainer：nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py:201–209 默认 LR=0.01、WD=3e-5、前景过采样 0.33、250 train iterations/epoch、50 validation iterations/epoch、1000 epochs、深监督开启；664–667 SGD momentum=0.99、Nesterov、PolyLR。实际 patch/batch 来自 Plans，不强行使用 EMCAD 的值。
- 同文件 710 起默认五折，存在 splits_final.json 则采用自定义划分；越界 fold 会回落到随机 80:20，所以 Synapse 本轮改用原作者排序病例、seed=12345、五折算法，仅允许 fold 0..4；ColonDB 保留固定 fold 0。EMCAD trainer.py:63–66, 469, 492, 523 使用 test_vol 做验证/候选选择，历史实验不可直接当无偏测试比较。
- 同文件 1356 起原生 best 按验证 EMA pseudo Dice；run/run_training.py:121–169 处理 best/latest/final 和预训练；预测默认 safetensors，原生严格 load_state_dict（predict_from_raw_data.py:144,532）。本次不实现 TopN，不用测试集筛选。
- 已确认 P1：ACDC 官方转换脚本 make_out_dirs 对 _EnvPath 使用不存在的 replace 方法。修改为 os.fspath，不改变标签或网络。真实转换未运行。
- 已确认 P2：paths.py 依赖环境变量，无上四级默认值；补充源码根目录上四级 data/nnUNet_raw、data/nnUNet_preprocessed、pretrained_pth 常量；训练结果默认项目 model_pth。外部 trainer 路径仍保持可选。
- P0 风险：Synapse 真实训练病例完整体/空间元数据、独立患者验证清单及统一 HD95 尚未确认；ColonDB 视频级划分尚未确认。不要用人工构造 spacing 伪装物理空间，不要把训练切片随意拼接。
- Synapse 映射由 EMCAD test_synapse.py:171–174 确认，1 aorta, 2 gallbladder, 3 left kidney, 4 right kidney, 5 liver, 6 pancreas, 7 spleen, 8 stomach。EMCAD utils/utils.py:492–498 颜色字典按颜色名排序而非 my_colors 的写法顺序；638–643 在 finally 关闭 figure。当前 nnU-Net 无对应自定义可视化入口，尚未移植该染色和统一指标。
- 本次新增的是原生格式结构预检和七个 Shell 入口，不是 NPZ/H5 适配完成；未改变核心模型，未改 EMCAD。正式训练需显式许可 ALLOW_FORMAL_TRAIN=1；该开关不代表科研验收通过。

- 追加 P0 风险：EMCAD utils/utils.py:410–435 中 GT 空且预测非空被赋 Dice/IoU=1，其他空情况 HD95=0，存在虚高重叠与虚低距离风险；参考工程不改动。统一指标待建立。
- 新增 stage_native.py：ColonDB 共享源目录转换及 Synapse 真 NIfTI manifest 转换。尚未真实运行。当前仍无原始 EMCAD NPZ/H5 直接转换。

- 新增 research/evaluate_native.py，按非背景病例-类别宏平均，空 GT 非空预测计 Dice=0，双方空为未定义，空表面距离不填 0，报告缺失数。该口径不同于 EMCAD 历史实现，所有模型需要统一重算。HD95/ASSD 用真实 spacing（Synapse）或 pixel（ColonDB），合成指标测试通过，真实 3D 数据未验证。可选 overlay 按参考 EMCAD 的颜色字典构造、overlay_masks 及 alpha=0.5 实现，实际渲染尚未验收。

本轮只读复核 EMCAD lib/experiment_paths.py、lib/project_paths.py、sh/start_train_synapse.sh、sh/install_sld_emcad.sh。参考工程输入上四级、输出项目本地、按核心超参数分层、独立后台安装。nnU-Net 不照搬 PVT、224、batch16、AdamW 或 EMCAD 的预训练依赖。当前 2d 单折实验不是完整五折多配置集成。
