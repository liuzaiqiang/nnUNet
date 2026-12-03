# 同一模型多种子串行实验

## 参考实现及适配

EMCAD 参考提交 49ad12e699e2b0366a2be9d3d490ed4f9c1f3885：sh/run_seed_queue.sh 按输入 seed 顺序 export SEED、source 单次训练脚本、wait 真实子进程，默认失败即停止；CONTINUE_ON_ERROR=1 后续继续但总退出码非零。sh/start_train_synapse.sh 把 SEED 交给 Python CLI，并写入实验目录和日志；lib/experiment_paths.py 把 seed 放在时间戳之前。参考队列默认只训练，不自动测试。

本项目原单次入口会 nohup 并 exit，不能直接 source 后 wait（队列会被退出，或子进程不属于队列）。因此新增 sh/run_seed_queue.sh 外层 nohup，内部调用相同 start_train_*.sh / start_test_*.sh，并由 nnunet_common.sh 的私有 NNUNET_QUEUE_SYNC=1 执行同一个 worker 的 exec 模式。每个阶段成为队列可 wait 的实际子进程，使用 setsid 独立进程组；不依赖日志正则、PID 轮询或最新目录扫描。单次公开脚本仍默认独立 nohup。每阶段写专属 receipt，明确返回训练 RUN_DIR、日志、退出状态和测试输出。队列不改变模型、损失、优化器、Plans、训练轮数或数据集划分。

## 使用方法

完成真实数据准备和环境/模型验收后，项目根目录：
```bash
ALLOW_FORMAL_TRAIN=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
ALLOW_FORMAL_TRAIN=1 bash sh/run_seed_queue.sh colondb 2222 3407 5678
```

只支持当前已有数据集 synapse、colondb，不扩展 ACDC/其他数据集。TopN 仍仅 Synapse，ColonDB 无条件关闭。队列不会自行执行 prepare，也不从旧训练恢复；每个 seed 是独立的新训练。固定同一 FOLD（Synapse 默认0、可选0..4；ColonDB固定0），它与 SEED 是不同概念；训练 seed 不改变固定原生五折 seed=12345。

训练和测试串行：
```bash
CONDA_BASE=/home/mlf/anaconda3 CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/nnunet CUDA_VISIBLE_DEVICES=0 FOLD=0 TOPN_ENABLED=0 QUEUE_TEST=1 ALLOW_FORMAL_TRAIN=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
```

QUEUE_TEST=1 时，自动读取刚完成该 seed 的实际 RUN_DIR，测试预先固定的原生 checkpoint_best.safetensors（内部验证 EMA）或 CHECKPOINT_NAME=checkpoint_final.safetensors；不会选 TopN 外部 Dice/HD95 最高者。自动评价开启，summary.json 必须存在才判成功。正式论文建议关闭 TopN 避免反复查看外部测试。默认 QUEUE_TEST=0 与参考队列一致。单次仍可使用 SEED=3407 ALLOW_FORMAL_TRAIN=1 bash sh/start_train_synapse.sh。

| 参数 | 默认 | 说明 |
|---|---|---|
| SEED | 单次2222 | 队列按位置参数逐个覆盖，范围0..4294967295；允许重复；非规范整数拒绝 |
| CONTINUE_ON_ERROR | 0 | 0失败即停止，1失败后继续，最终仍非零 |
| QUEUE_TEST | 0 | 1每次完整训练后调用单次测试 |
| CHECKPOINT_NAME | checkpoint_best.safetensors | 预先固定原生 best/final，不允许 TopN候选作为队列测试权重 |
| FOLD | 0 | 同一队列固定折号 |
| ALLOW_FORMAL_TRAIN | 0 | 必须显式1，保留长训练保护 |
| RUN_PURPOSE | 空 | 可选队列实验说明 |
| CONDA_BASE / CONDA_ENV_PREFIX | 公共入口默认 | 子任务自动激活，命令行统一覆盖 |
| CUDA_VISIBLE_DEVICES | 0 | 同一队列固定训练 GPU |
| TOPN_ENABLED / TOPN_SIZE 等 | 原有配置 | 仅 Synapse 可用，其他数据集无条件禁用 |

## 真正设置训练种子

research/native_cli.py 在原生训练入口前调用 research_seed.apply_seed，设置 Python random、NumPy、torch.manual_seed、CUDA manual_seed_all；Shell 在解释器启动前设置 PYTHONHASHSEED。原生 get_dataloaders 保留 NonDetMultiThreadedAugmenter，但 seeds 参数由 NumPy SeedSequence 按训练和内部验证分别派生；原生直接 CLI 未配置研究 seed 时仍用 seeds=None。这个参数控制增强器接受的种子列表，不声称所有第三方变换内部 RNG 都被控制。没有修改原生 cuDNN deterministic=False/benchmark=True 策略；多进程到达顺序、第三方随机变换和 GPU 算子仍可能非确定性，因此同 seed 不保证逐位复现。恢复时默认取 config 的 seed，校验显式 seed；断点未恢复完整 RNG/增强状态，不保证和连续训练轨迹完全相同。旧版实验没有 seed 字段时仍可不指定 seed 恢复/测试。

## 日志和权重

训练目录增加 fold_0/seed_2222/时间戳_随机后缀/，并在 config.json 记录实际 seed 与划分 seed；单次 logs 文件名含 fold 和 seed。队列独立目录 logs/seed_queue_synapse_fold0_时间戳_随机后缀/，包含 queue.log、queue.pid、queue.exitcode、seeds.txt、results.tsv 及各次运行 seed_2222_20261204090000 等秒级时间戳目录下的 train/test receipts。results.tsv 保存运行序号 run_index、开始时间戳 run_timestamp、训练/测试真实状态、RUN_DIR、训练日志、测试日志及测试输出目录。测试指标在各输出 evaluation/summary.json，未自动汇总平均值；科研统计应包含所有预定 seed 并报告失败，不按外部指标挑最优。

队列 wait 训练阶段真实退出，再验证 checkpoint_final.safetensors 存在（防止原生优雅中断仅有 latest 却被误判完成）；若启用测试，wait 测试及评价结束再开始下一个 seed。默认错误立即停，继续模式不隐瞒失败。正常完成 queue.exitcode=0；后台提交返回0不等于训练完成。用 tail -f 查看 queue.log；同时核对单次日志。向 queue.pid 指向且已核实身份的监督进程发送 TERM，会尝试终止当前独立阶段进程组并停止后续 seed。TERM 不是原生保证保存 checkpoint 的优雅训练退出信号，不保证保存最近 epoch；SIGKILL、宕机或第三方脱离进程组不保证退出码/完整清理。不要并行启动多个占用同一 GPU 或共享预处理写入的队列；本队列保证自身正常阶段串行，不是跨服务器 GPU 调度器。

## 验收范围

当前已对新队列精确文件执行 Bash 语法检查和模拟启动器测试；实际 CPU 随机初始化及种子派生通过。真实 Conda、完整 nnU-Net GPU 多种子训练、增强子进程随机性及测试端到端未运行。保持原先验收状态，不声称模型指标或显存已经通过验证。


## 后台启动与队列互斥加固

单次 train/test 和队列外层仍使用 nohup。派生子进程前忽略 SIGHUP，Conda 自动发现和激活均在后台 worker 中进行。队列内部通过 setsid、exec 和 wait 等待真实阶段退出，并检查同一进程组有无非僵尸子进程。正常收尾最多等待约2秒，仍有残留或无法检查时停止整个队列（退出6），不受 CONTINUE_ON_ERROR 影响。发现残留时尝试 TERM。同项目、本机、同 CUDA_VISIBLE_DEVICES 首设备标识的队列使用 logs/.queue_locks 下 flock 互斥；重复提交退出7，不同设备标识可分别排队。不要删除运行中的锁文件。保护不覆盖独立单次训练、其他 checkout、其他项目、设备别名或额外 TOPN_GPU，不是全机 GPU 调度器。进程自行脱离进程组、强制杀死或宕机时不保证全部清理。QUEUE_TEST 默认0，显式设1后训练和测试均串行。

## 相同种子重复运行

允许 `ALLOW_FORMAL_TRAIN=1 bash sh/run_seed_queue.sh synapse 2222 2222 3407 2222`，按输入顺序执行四次独立新训练，不去重。队列在每次实际开始时获取 date +%Y%m%d%H%M%S，例如 seed_2222_20261204090000、seed_2222_20261204150000、seed_3407_20261204210000、seed_2222_20261205030000（示例时间）。不再使用运行序号命名目录。仅当同秒目录已存在时等待下一秒。results.tsv 保留 run_index 供追踪顺序，并记录 run_timestamp；seeds.txt 保留重复值和原顺序。训练权重仍位于原 seed 层级内的独立时间戳_随机后缀目录，原日志随机后缀保证隔离；不复用已有权重。相同 seed 的重复运行可用于检查复现稳定性，不等同于不同 seed 的统计实验。GPU互斥、失败策略、TopN、训练参数不变。
