# 如何运行（未验收，不是可以直接开始正式训练的保证）

在目标分支的项目根目录执行。先确认独立病例/视频划分。ColonDB 准备入口可从 EMCAD 的公共目录进行原生格式转换；Synapse 需真实 NIfTI manifest。转换和训练均未在目标服务器验收。

```bash
git fetch origin codex_deal_1
git switch codex_deal_1
git merge --ff-only origin/codex_deal_1
bash sh/install_nnunet.sh
# 等安装日志中的 exitcode=0，并核实 GPU CHECK: PASS，再继续。
conda activate nnunet
python -m unittest nnunetv2.tests.test_paths
for f in sh/*.sh; do bash -n "$f" || exit 1; done
```

本分支默认约定 Dataset801_Synapse、Dataset802_ColonDB，可通过 NATIVE_DATASET 覆盖，不能假设服务器已有这些目录。Synapse 默认读取上四级 data/Synapse/nnunet_manifest.json，清单须标注真实 18 train / 12 test 病例；prepare 自动调用原作者五折算法（见 DATASET_ADAPTATION.md）。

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

RUN_DIR 来自训练入口输出；默认 checkpoint_best.safetensors，若原始权重确实为 .pth 则显式设置 CHECKPOINT_NAME。测试默认输出原生预测、日志与独立评价 CSV/JSON；设置 SAVE_PNG=1 才生成叠加图。模型输出位于 model_pth/数据集/trainer_nnUNetTrainer/config_2d/patch_真实尺寸/batch_真实批量/epochs_1000/optimizer_SGD/lr_0.01/pretrain_none或哈希前缀/fold_折号/seed_种子/时间随机后缀/原生数据集/Trainer__Plans__2d/fold_折号。训练日志位于项目 logs/。验证和恢复使用原训练目录。已实现默认 nohup 后台运行、独立 PID 文件及退出码记录；Synapse 专属 TopN 与多种子串行队列已实现。

### 独立评价及图片
测试入口默认 EVALUATE=1，输出 evaluation/per_case_class.csv 和 summary.json，SAVE_PNG=0（避免逐切片大量绘图）。需要图片时在独立环境安装参考 EMCAD 同版本依赖：python -m pip install segmentation-mask-overlay==0.3.4。测试可设置 SAVE_PNG=1，也可不重新推理，在已经生成的固定预测目录上执行：

```bash
python research/evaluate_native.py /实际/nnUNet_raw/Dataset801_Synapse /实际/predictions /新评价输出目录 synapse --save-png
python research/evaluate_native.py /实际/nnUNet_raw/Dataset802_ColonDB /实际/predictions /新评价输出目录 colondb --save-png
```
输出目录必须不存在。图片的颜色构造和 alpha 与参考 EMCAD 一致，但尚未对实际效果逐器官比较；CT 灰度归一化、朝向及真实数据映射需要人工验收。SAVE_PROBABILITY=1 使用原生预测导出，当前 evaluator 仅计算 hard MAE。未经正式模型验收不得启动长训练或使用正式测试集调参。

## 所有实验 Shell 入口默认后台运行

sh/ 下六个 start_*.sh 通过 nnunet_common.sh 统一后台化；不需要手工添加 nohup 或 &。数据转换、预处理、训练、恢复、验证、测试以及预测后的评价和可选 PNG 均在后台监督进程中顺序执行。原作者 CI 和集成测试脚本不是实验启动入口，保持原状。

启动后终端立即显示 PID、LOG_FILE、PID_FILE、EXIT_FILE 和 tail -f 命令。PID 为监督整个流程的 Bash PID，不是 Python 子进程。日志位于项目 logs/，文件名为 DatasetXXX_Name_任务模式_fold折号_时间戳_随机后缀.log；同名 .pid 保存后台 PID，.exitcode 在后台任务正常退出或可捕获的错误退出时写入实际退出码。0 表示流程成功，非 0 表示失败；文件尚不存在不等于成功（可能仍在运行或被强制终止）。训练 RUN_DIR 和测试 OUTPUT 会写入日志。测试目录保留 test.log 及 evaluation.log。只需按终端输出执行 tail -f 日志路径；Ctrl+C 仅退出 tail，不停止后台任务。使用 nohup 可避免 SIGHUP，不能防止服务器重启、强制杀进程或调度器回收资源。必须等准备任务 exitcode=0 且日志确认完成，再开始训练；不要对同一共享缓存同时启动重复准备，亦不要同时恢复/验证同一个训练目录。正式训练保护开关仍然有效，后台提交成功不代表真实模型验收通过。

## 本轮默认路径及 Synapse 划分更新

- 直接执行 bash sh/start_prepare_synapse.sh 或 bash sh/start_prepare_colondb.sh 即使用默认数据集编号及公共路径；真实数据需要提前到位。数据及预训练权重默认上四级，训练生成的权重/日志留在项目本地，符合 EMCAD 参考目录布局。
- Synapse 外部 18/12 固定。原生 KFold(shuffle=True, random_state=12345) 在 18 例生成五折；FOLD 默认 0，可设置 0..4。完整五折需要分别训练并按原生方法组织集成，不是一个 fold 就完成完整 nnU-Net。现有旧版单折 splits_final.json 会明确报错；备份旧划分到不被原生读取的文件名后，再运行 prepare 生成五折。不要在旧任务运行时修改共享缓存。旧训练目录不得套用新 split；resume/test 核对 config 中的 fold、病例列表、Plans 和数据集 JSON 哈希。
- 测试/恢复仍显式指定 RUN_DIR，不自动猜测最佳权重。可用 FOLD=2 RUN_DIR=/实际折2目录 bash sh/start_test_synapse.sh。相对 PRETRAINED_WEIGHT 从公共 pretrained_pth 解析；默认空表示随机初始化。
- 安装默认 Python 3.11、torch 2.8.0+cu126、torchvision 0.23.0+cu126，版本满足仓库约束，但不是原作者精确锁定的组合。GPU 驱动需支持 CUDA 12.6 wheel；实际安装、显卡驱动和依赖兼容性未在目标机器验证。安装脚本默认后台运行，输出总日志、阶段日志、PID 和 exitcode，已存在 nnunet 环境默认拒绝修改。REQUIRE_CUDA=0 允许无卡安装但不代表 GPU 验收通过。

直接使用原生 CLI 的 -pretrained_weights 相对路径同样解析到 PRETRAINED_DIR（默认上四级 pretrained_pth）；若要从当前目录加载其他文件，请传入绝对路径。恢复与推理的 checkpoint 仍从显式 RUN_DIR/原生模型目录读取，不受此解析影响。原作者其他通用数据转换工具、模型下载工具和预训练专用 Trainer 仍有其各自明确的输入参数；本轮未声称整个仓库所有历史工具都改为无参数自动定位。

## TopN 观察与服务器环境

仅 Synapse 训练/恢复默认启用后台 TopN（TOPN_ENABLED=1、TOPN_SIZE=6、TOPN_DICE_THRESHOLD=0），ColonDB、ACDC 等其他数据集无条件关闭，按内部验证 pseudo Dice 入榜，外部测试完整推理只用于观察。正式独立测试实验建议 TOPN_ENABLED=0。权重、榜单、日志与边界说明见 [TOPN_OBSERVATION.md](TOPN_OBSERVATION.md)。

六个实验脚本自动激活 Conda，默认 base /home/mlf/anaconda3（未指定且不存在时自动发现），默认环境 base/envs/nnunet。自定义服务器：

```bash
CONDA_BASE=/home/lzq/lzqEnvs/miniconda3 CONDA_ENV_PREFIX=/home/lzq/lzqEnvs/miniconda3/envs/nnunet bash sh/start_prepare_synapse.sh
CONDA_BASE=/home/lzq/lzqEnvs/miniconda3 CONDA_ENV_PREFIX=nnunet bash sh/install_nnunet.sh
```

不需要手工 conda activate；显式 CONDA_BASE= CONDA_ENV_PREFIX= 可禁用自动激活（仅在已有正确 Python 时使用）。安装脚本用于创建/安装环境，必须等安装成功再准备数据。

## 同一模型多种子连续运行

先准备并验收数据集；执行 `ALLOW_FORMAL_TRAIN=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678`。支持现有 synapse 和 colondb，不新增其他数据集。默认只训练，QUEUE_TEST=1 则每个 seed 训练完成后自动测试；CONTINUE_ON_ERROR=1 则失败后继续，但队列最终仍返回非零。固定 FOLD、模型及其余超参数，训练 SEED 与 Synapse 固定划分 seed=12345 无关。队列自动后台运行、独立日志与退出码；详细说明见 [SEED_QUEUE.md](SEED_QUEUE.md)。


单次 train/test 与多种子队列默认 nohup，父入口先忽略 HUP，Conda 探测及激活在后台执行。启动返回仅表示提交成功；实际状态看退出码文件。同项目本机同训练 GPU 标识的队列互斥，重复提交退出7，阶段退出后仍有同组活跃子进程时停止整队列（6）。详见 SEED_QUEUE.md。

队列允许重复 seed，例如 `ALLOW_FORMAL_TRAIN=1 bash sh/run_seed_queue.sh synapse 2222 2222 3407 2222`；每个位置均启动独立新训练，按每次实际开始的秒级时间戳区分回执（seed_2222_YYYYMMDDHHMMSS），权重及日志不会复用前次目录。

## 启动参数与权重溯源

原有 config.json 仍是首次训练核心参数、病例划分、Plans 哈希、预训练权重哈希和 TopN 配置的权威记录；原生 plans.json、dataset.json、dataset_fingerprint.json、debug.json、training_log 和 checkpoint 仍由原 Trainer 生成。新增 initial_launch 关联首次训练日志、PID、退出码及相对 launch.json 路径。

所有六个公开入口及队列子任务在后台日志打印 [LAUNCH SETTINGS]、[PARAM]、[COMMAND]；训练/恢复/内部验证在真正运行 CLI 前打印原 config.json。新 launch_metadata.py 只记录显式参数白名单，采集实际命令 argv、Python/Conda 及关键包版本、主机、Git 提交/分支/已跟踪文件变动、GPU 清单与驱动、配置文件 SHA-256。测试额外记录启动时选中 checkpoint 的 SHA-256、训练 seed、预测及独立评价命令；不读取图像像素、不初始化 CUDA、不转储整个环境。可选探测缺失或超时记为 error/null，不伪造值。仅启动时一次采集，非每 epoch。

持久化路径：项目 logs/ 与对应 .log 同名的 .launch.json；训练、恢复、内部验证在 RUN_DIR/launch_records/本次日志名/launch.json 和 exit_status.txt；测试在 RUN_DIR/test_results/predict_随机后缀/launch.json 和 exit_status.txt。准备任务只存全局 launch.json，记录实际规划命令，转换命令写日志。早期激活或预检失败时可能还未生成 JSON，此时查询原 .log 和 .exitcode。所有记录在后台执行，不阻塞前台提交。恢复及测试不会覆盖首次 config.json。测试权重哈希是启动时读取的文件，勿同时修改该权重。Git dirty 状态不是完整源码快照，数据集 JSON/划分哈希也不是全部图像哈希。实际训练增强进程数、优化器、loss、AMP 等以原生 debug.json 和训练日志为准，WORKERS 为预处理/预测 worker 参数，不等同训练增强进程数。TopN 仍仅 Synapse；非 Synapse 不记录无效 TopN 参数。没有新增训练算法或改变原生超参数。

## 文件加载状态诊断

所有现有 Shell 实验入口的 stdout/stderr 继续写入原有日志。新增 [LOAD_OK]（已完成指定读取/写入网络步骤）、[LOAD_FAILED]（加载或检查失败，原异常继续抛出）、[LOAD_SKIPPED]（未配置预训练，或原生恢复无可用 checkpoint 而回退新训练）。日志包含时间、进程 PID、kind、source 路径和必要说明。不能把文件存在或 checkpoint 反序列化成功等同于模型权重成功应用：请查看 pretrained.model_applied、training.checkpoint_restore、inference.model_applied；pretrained.transfer_summary 记录成功迁移的 state_dict 条目数（不是独立参数量），原分割层保留。恢复另外记录实际 epoch、优化器/AMP 状态是否真正恢复，缺失训练状态仍遵循原作者逻辑及告警。测试/TopN 的独立预测子进程同样走原生加载入口，TopN 内的日志仍在各候选报告 inference.log/evaluation.log。

配置 JSON、Plans、split、病例属性、原始图像/标签、预处理图像/标签、独立评价输入均在实际读取处记录；NPY/Blosc2 映射仅标记 open 成功，preprocessed.patch_read 在实际图像及标签裁剪读取后输出。频繁数据读取按进程、读取类型、数据目录或 dataloader 首次成功记录，不逐 epoch/patch 刷屏；多 worker 各有首次日志，异常不去重。关键权重和配置按进程及文件路径记录，推理参数应用按参数集记录。不同任务及独立 TopN 观察子进程有各自记录。未配置权重时明确标记跳过，不新增预训练。日志输出 stderr，避免污染预检返回的纯 RUN_DIR stdout。Shell 预检查缺失或空文件会明确报告 source 和原因。只添加日志钩子，不为检查成功额外读取权重/样本、不改变加载器安全限制、训练/测试参数或 TopN 机制；原始上游其他未适配的工具不承诺全部覆盖。

快速筛选：

```bash
grep -E 'LOAD_OK|LOAD_FAILED|LOAD_SKIPPED' /实际路径/训练或测试.log
```
