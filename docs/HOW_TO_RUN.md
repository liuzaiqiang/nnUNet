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

RUN_DIR 来自训练入口输出；默认 checkpoint_best.safetensors，若原始权重确实为 .pth 则显式设置 CHECKPOINT_NAME。测试默认输出原生预测、日志与独立评价 CSV/JSON；设置 SAVE_PNG=1 才生成叠加图。模型输出位于 model_pth/数据集/config_2d/patch_真实尺寸/batch_真实批量/epochs_1000/lr_0.01/fold_0/时间随机后缀/原生数据集/Trainer__Plans__2d/fold_0。训练日志位于项目 logs/。验证和恢复使用原训练目录。已实现默认 nohup 后台运行、独立 PID 文件及退出码记录；TopN 和 seed 队列尚未实现。

### 独立评价及图片
测试入口默认 EVALUATE=1，输出 evaluation/per_case_class.csv 和 summary.json，SAVE_PNG=0（避免逐切片大量绘图）。需要图片时在独立环境安装参考 EMCAD 同版本依赖：python -m pip install segmentation-mask-overlay==0.3.4。测试可设置 SAVE_PNG=1，也可不重新推理，在已经生成的固定预测目录上执行：

```bash
python research/evaluate_native.py /实际/nnUNet_raw/Dataset801_Synapse /实际/predictions /新评价输出目录 synapse --save-png
python research/evaluate_native.py /实际/nnUNet_raw/Dataset802_ColonDB /实际/predictions /新评价输出目录 colondb --save-png
```
输出目录必须不存在。图片的颜色构造和 alpha 与参考 EMCAD 一致，但尚未对实际效果逐器官比较；CT 灰度归一化、朝向及真实数据映射需要人工验收。SAVE_PROBABILITY=1 使用原生预测导出，当前 evaluator 仅计算 hard MAE。未经正式模型验收不得启动长训练或使用正式测试集调参。

## 所有实验 Shell 入口默认后台运行

sh/ 下六个 start_*.sh 通过 nnunet_common.sh 统一后台化；不需要手工添加 nohup 或 &。数据转换、预处理、训练、恢复、验证、测试以及预测后的评价和可选 PNG 均在后台监督进程中顺序执行。原作者 CI 和集成测试脚本不是实验启动入口，保持原状。

启动后终端立即显示 PID、LOG_FILE、PID_FILE、EXIT_FILE 和 tail -f 命令。PID 为监督整个流程的 Bash PID，不是 Python 子进程。日志位于项目 logs/，文件名为 DatasetXXX_Name_任务模式_时间戳_随机后缀.log；同名 .pid 保存后台 PID，.exitcode 在后台任务正常退出或可捕获的错误退出时写入实际退出码。0 表示流程成功，非 0 表示失败；文件尚不存在不等于成功（可能仍在运行或被强制终止）。训练 RUN_DIR 和测试 OUTPUT 会写入日志。测试目录保留 test.log 及 evaluation.log。只需按终端输出执行 tail -f 日志路径；Ctrl+C 仅退出 tail，不停止后台任务。使用 nohup 可避免 SIGHUP，不能防止服务器重启、强制杀进程或调度器回收资源。必须等准备任务 exitcode=0 且日志确认完成，再开始训练；不要对同一共享缓存同时启动重复准备，亦不要同时恢复/验证同一个训练目录。正式训练保护开关仍然有效，后台提交成功不代表真实模型验收通过。
