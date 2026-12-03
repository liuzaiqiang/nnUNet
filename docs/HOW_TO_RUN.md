# 如何运行（未验收，不是可以直接开始正式训练的保证）

在目标分支的项目根目录执行。先确认独立病例/视频划分。ColonDB 准备入口可从 EMCAD 的公共目录进行原生格式转换；Synapse 需真实 NIfTI manifest。转换和训练均未在目标服务器验收。

```bash
git fetch origin codex_deal_1
git switch codex_deal_1
git merge --ff-only origin/codex_deal_1
conda create -n sld_nnunetv2 python=3.11 -y
conda activate sld_nnunetv2
python -m pip install -e .
python -m unittest nnunetv2.tests.test_paths
for f in sh/*.sh; do bash -n "$f" || exit 1; done
```

NATIVE_DATASET 必须由实际转换后的目录名提供，以下 801/802 仅示例编号，不代表服务器已有这些目录。先设置共享原生数据目录及独立 splits_final.json（见 DATASET_ADAPTATION.md）。

```bash
SYNAPSE_MANIFEST=/实际病例级清单.json NATIVE_DATASET=Dataset801_Synapse bash sh/start_prepare_synapse.sh
NATIVE_DATASET=Dataset802_ColonDB bash sh/start_prepare_colondb.sh
```

以下训练命令仅在完成独立的实际 GPU 冒烟验收后使用；当前没有短训练入口，不要用正式测试集进行调试。

```bash
ALLOW_FORMAL_TRAIN=1 NATIVE_DATASET=Dataset801_Synapse bash sh/start_train_synapse.sh
ALLOW_FORMAL_TRAIN=1 NATIVE_DATASET=Dataset802_ColonDB bash sh/start_train_colondb.sh
MODE=validate RUN_DIR=/实际训练目录 NATIVE_DATASET=Dataset801_Synapse bash sh/start_train_synapse.sh
MODE=validate RUN_DIR=/实际训练目录 NATIVE_DATASET=Dataset802_ColonDB bash sh/start_train_colondb.sh
MODE=resume ALLOW_FORMAL_TRAIN=1 RUN_DIR=/实际训练目录 NATIVE_DATASET=Dataset801_Synapse bash sh/start_train_synapse.sh
RUN_DIR=/实际训练目录 NATIVE_DATASET=Dataset801_Synapse bash sh/start_test_synapse.sh
RUN_DIR=/实际训练目录 NATIVE_DATASET=Dataset802_ColonDB bash sh/start_test_colondb.sh
```

RUN_DIR 来自训练入口输出；默认 checkpoint_best.safetensors，若原始权重确实为 .pth 则显式设置 CHECKPOINT_NAME。测试只输出原生预测和日志，不自动生成统一指标及论文图。模型输出位于 model_pth/数据集/config_2d/patch_真实尺寸/batch_真实批量/epochs_1000/lr_0.01/fold_0/时间随机后缀/原生数据集/Trainer__Plans__2d/fold_0。训练日志位于项目 logs/。验证和恢复使用原训练目录。未实现自动后台 PID、TopN、seed 队列。
