# Synapse 专属 TopN 训练轨迹观察与测试隔离

## 参考实现审计

EMCAD 只读参考提交 49ad12e699e2b0366a2be9d3d490ed4f9c1f3885：trainer.py 第 63 行起和 469–549 行、utils/synapse_candidate_selection.py、sh/start_train_synapse.sh、test_topn_port.py。参考版本每轮在 test_vol 完成基础 Dice，阈值（百分数）含等号，未满 N 允许入榜，满 N 时必须严格超过末位；持平保留较早 epoch。入榜后再计算完整 Dice、HD95、IoU、ASD，保存 epoch 命名权重、CSV/JSONL、manifest，再删除被挤出榜单的权重。参考版本确实以 test_vol 为选择集；nnU-Net 不复制这个选择依据，否则 12 例就不再是独立测试。

## nnU-Net 实现

原生 run_training 仍在训练 dataloader 执行 train_step（backward 与 optimizer.step），随后内部 val dataloader 在 torch.no_grad 下进行验证。on_validation_epoch_end 汇总 mean_fg_dice。新增观察器仅在 on_epoch_end 的原生 best/latest 保存规则之后调用。TopN 的 rank_dice 为本轮内部验证 mean_fg_dice（未平滑的 patch 级 pseudo Dice，0..1），不是外部病例 Dice，也不是原生 best 用的 EMA pseudo Dice。默认 threshold=0，不套用 EMCAD 84.10。入榜判断先于任何外部推理。TopN 开关为 0 时不执行额外测试，不改变原生训练或 checkpoint 规则。仅 Synapse 原生 2d 单设备默认 Trainer 支持此机制。ColonDB、ACDC 及其他任何数据集无条件禁用 TopN，即使显式传入 TOPN_ENABLED=1 也不执行；其他 Trainer、DDP、fold=all 及关闭 checkpointing 时拒绝启用。

候选权重：从训练网络 state_dict 获得参数和持久缓冲区的 detach().cpu().clone()，不修改 training 模式，不 forward/backward/optimizer.step，不加载权重回训练网络。写出带 network_weights、trainer_name、configuration、mirroring axes、current_epoch 的真实 PyTorch .pth；observation_only=True，不含 optimizer/logging 等训练状态，不能用于 resume。原生 checkpoint_best/latest/final 仍是 .safetensors。

独立 Python 子进程用只读快照的副本和原生 plans.json/dataset.json 构造预测网络，调用原生 predict_entry_point_modelfolder、严格加载 state_dict、eval、torch.inference_mode 进行全部外部病例预测；随后由独立评价脚本读取 labelsTs。Synapse 必须有完整 12 例，检查 imagesTs、labelsTs、prediction 和 summary 的病例 ID 一致。原生内部验证仍仅来自 18 例五折，不让 imagesTs 进入训练或验证。外部结果只用于命名、报告，不能覆盖 rank_dice/epoch/admitted 字段，亦不参与原生 best、LR、early stop 或损失。快照 SHA256 前后核对。预测错误时记录 observation_failed 和 NA 文件名，仍按内部 score 入榜；不会因外部指标失败而改变训练策略。磁盘/权重文件损坏等基础设施错误会明确报错。

外部评价使用现有 research_v1_nonbackground_undefined_excluded 口径，Dice 文件名以百分数显示，Synapse HD95 单位 mm（真实 spacing）。空表面距离为未定义而非 0，报告有效/缺失数；不能把此口径直接与 EMCAD 历史空类处理混用。若完全没有有效 HD95，使用 NA 而不造数。默认保留每个入榜事件的 summary.json/per_case_class.csv 与两阶段日志；临时原始预测不长期保留，避免每次候选都占据大量磁盘。

## Shell 参数

| 参数 | 默认 | 含义 |
|---|---|---|
| TOPN_ENABLED | 1（仅 Synapse 训练入口；原生 CLI 不设置时为0） | 0 禁用，1 启用；仅 Synapse train/resume 有效 |
| TOPN_SIZE | 6 | 动态榜单保留权重的最大数量（不含原生 checkpoints） |
| TOPN_DICE_THRESHOLD | 0 | 内部验证 pseudo Dice 最低百分比，0..100 |
| TOPN_DEVICE | cuda | 独立推理进程的设备；可用 cpu |
| TOPN_GPU | 空 | 独立进程继承训练的 CUDA_VISIBLE_DEVICES；非空为显式物理 GPU 编号 |
| TOPN_WORKERS | 1 | 预测预处理及导出进程数 |
| TOPN_DISABLE_TTA | DISABLE_TTA | 默认镜像 TTA，与测试配置一致；可明确固定为0/1 |

例如（完成数据/环境验收后）：

```bash
CONDA_BASE=/home/mlf/anaconda3 CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/nnunet \
CUDA_VISIBLE_DEVICES=0 TOPN_ENABLED=1 TOPN_SIZE=8 TOPN_DICE_THRESHOLD=0 \
ALLOW_FORMAL_TRAIN=1 bash sh/start_train_synapse.sh
```

同卡独立推理额外占显存，可指定 TOPN_GPU=1 或 TOPN_DEVICE=cpu。子进程关闭 nnUNet_compile 并启用 --not_on_device 来减少 GPU 内存压力；不能保证所有 Plans 都不会 OOM。训练进程同步等待候选的完整评估结束，再进入下一 epoch。运行时间可能明显增加；N 是同时保留的文件数，不是整个训练过程中完整评价次数。观察失败看 reports 下日志。

## 目录和恢复

位于原有超参数拼接目录内，原生 fold_0/topn/：
- epoch_007_dice_85.1234_hd95_12.5000.pth（示例指标，非实测）
- manifest.json：当前按内部 rank_dice 降序、epoch 升序排列的前 N 项，原子替换。
- history.csv / history.jsonl：每轮入榜与否，入榜者外部指标、有效计数、文件哈希、状态、耗时及报告路径。
- reports/epoch_007/attempt_时间戳/{inference.log,evaluation.log,summary.json,per_case_class.csv}：完整评估的病例和器官指标。

新候选发布 manifest 后才删除末位候选；历史和报告保留。若崩溃导致额外未入榜文件，下一次加载榜单归档到 orphaned。恢复必须保持 TopN 配置相同；原生 checkpoint 回滚到早于榜单最后记录的 epoch 时，将旧 topn 整体归档为 topn_rollback_时间戳，重新开启新轨迹，避免未来 epoch 混入。归档不计当前榜单 N；需要用户按存储需要清理。正常续训复用当前 manifest。Shell 对同一 RUN_DIR 训练/恢复/内部验证使用 flock 避免并发写入（直接原生 CLI 不受该 Shell 锁保护）。

独立复查某个观察权重可显式设置 CHECKPOINT_NAME=topn/epoch_007_dice_85.1234_hd95_12.5000.pth；这个操作不是正式测试模型选择。默认仍使用原生 checkpoint_best。不能根据已观察外部 Dice/HD95 决定报告哪个候选、挑选 fold、改变模型结构、学习率、epoch、阈值或下一次实验，否则即使没有反向传播也会发生测试集信息泄露。若需要严谨独立测试，使用 TOPN_ENABLED=0，将 12 例保留至训练和方案固定后；如果反复查看用于决策，应把这 12 例称为开发/观察集，另设从未使用的测试集。

## Conda 自动激活

六个实验入口统一在 nnunet_common.sh 配置 CONDA_BASE、CONDA_ENV_PREFIX；默认优先 /home/mlf/anaconda3，未显式指定且该路径不存在时尝试当前 CONDA_EXE/conda 自动发现，环境默认 base/envs/nnunet。可改默认值或在任意启动命令前覆盖；CONDA_ENV_PREFIX 支持绝对路径或环境名。后台 worker 执行 source conda.sh 和 conda activate，失败则记录日志并退出，不偷偷改用别的 Python。两个变量同时显式设为空字符串时关闭自动激活，使用当前环境。PYTHON_BIN 默认激活后的 python。安装脚本也支持 CONDA_BASE 和 CONDA_ENV_PREFIX（绝对前缀或环境名），未指定后者时使用 ENV_NAME=nnunet；不会自动删除已有环境，不安装到 base。实际服务器路径需自行确认。

## 数据集范围限制

公共 Shell 在非 Synapse 或非训练/恢复时强制关闭 TopN；Python Trainer 在读取 TopN 环境变量前同时核对 DatasetXXX_Synapse 名称及八器官标签映射；观察器构造时再次核对。ColonDB 不写入 TopN 配置，不产生榜单或候选权重，测试入口拒绝 TopN 候选路径。其他数据集保持原生流程，不扩展 ACDC 等数据集。
