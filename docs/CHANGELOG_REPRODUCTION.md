# 复现变更记录（初步）

1. nnunetv2/paths.py：从无默认环境路径改为源码根上四级共享 data 和 pretrained_pth，保留环境变量优先，模型输出本地。P2。未改网络。新增 paths 单测，未运行。
2. nnunetv2/tests/test_paths.py：隔离旧 unset 场景，新增默认目录断言。未运行。
3. nnunetv2/dataset_conversion/Dataset027_ACDC.py：用 os.fspath 替换错误的 _EnvPath.replace。P1。未运行真实 ACDC。
4. research/preflight.py：新增原生数据格式结构预检、固定 fold 0、plans 参数读取、实验目录及 config。不是原始数据转换器，不证明真实患者级划分。
5. sh/：新增七个入口文件，原生准备、训练/验证/恢复、预测，统一配置和中文注释。没有改动原作者 CI shell。未执行。
6. docs/：记录审计、数据阻塞、配置与命令；尚未完整逐行注释 279 个 Python 文件。

7. research/stage_native.py：新增明确固定划分的 ColonDB 与 Synapse NIfTI 转换、只读源数据、哈希及文件结构检查。未运行真实数据。
8. docs/NNUNET_MODEL_GUIDE.md：中文模型学习手册，覆盖原生框架、版本区别、原生训练及验证、指标与剩余风险。

9. research/evaluate_native.py：独立指标、CSV/JSON、可选可视化和错误图；合成指标及 ColonDB 完美掩膜 CSV/JSON 测试 PASS，真实 3D/overlay 未测试。测试入口增加 EVALUATE/SAVE_PNG；原生预测不改变。

10. sh/nnunet_common.sh：为六个公开实验入口统一 nohup 后台监督整个任务，包括数据准备、训练、恢复、验证、测试和预测后的独立评价/绘图；唯一日志、PID 文件、实际退出码，训练日志不重复落盘；保留原生模型、训练参数和正式训练保护。七个脚本 bash -n 通过；使用模拟 Python CLI 验证后台生命周期、SIGHUP 和错误传播，不代表实际模型/GPU 验收。

11. Synapse 恢复原作者五折规则；固定外部 18/12，使用官方 generate_crossval_split，不手工分 val；ColonDB 不变。旧单折文件拒绝覆盖。新增默认原生数据集编号、上四级 Synapse manifest 路径、Trainer/SGD/预训练标识等核心参数目录；恢复/测试核对 config 元数据。原生 CLI 使用受保护主模块入口。七个研究 shell 的核心参数补充中文解释，后台逻辑保留。新增后台 Conda 安装脚本 install_nnunet.sh；更新学习手册和运行说明。尚未完成全项目每行 200 字注释，目标 GPU 环境及真实数据未运行。

12. paths.py 增加预训练相对路径解析，原生 load_pretrained_weights 接入，新增默认与显式路径测试；绝对路径不变，恢复/测试路径不变。旧 CLI 相对路径改为共享根语义，若需指定当前目录请使用绝对路径。

13. 只读审计 EMCAD 的 trainer.py、utils/synapse_candidate_selection.py、test_topn_port.py 和 Synapse launcher，新增 nnunetv2/training/topn_observer.py、原生 epoch-end opt-in 观察钩子及单元测试。内部验证 pseudo Dice 排名，独立子进程评估外部全病例，保存真实 .pth（仅推理）及动态前 N、CSV/JSONL/manifest、报告和回滚归档；原生 safetensors 保存规则不变。七个 TopN 相关开关集中到公共 shell，训练 config 保存观察配置；六个实验入口自动加载指定 Conda，安装入口支持自定义环境路径/名称；同 RUN_DIR 写任务加锁。

14. 按补充要求将 TopN 限定为 Synapse 专属：Shell 其他数据集强制关闭；Trainer 在读取 TopN 配置前核对数据集名称及标签；观察器二次校验；非 Synapse config 不写 TopN 字段，测试不接受 TopN 候选路径。移除 ColonDB TopN 支持，不扩展 ACDC 或其他数据集。保留其他数据集原生 checkpoint、Conda、后台及既有数据适配。

15. 只读学习 EMCAD sh/run_seed_queue.sh、单次 Synapse train/test 入口及 lib/experiment_paths.py，增加同一模型多种子串行后台队列（默认训练，可选逐 seed 测试）。新增 SEED 实际初始化及增强器 NumPy worker seed 列表、权重目录 seed 层级、日志与 config 记录，原生划分不变。公共入口新增队列私有同步/receipt 模式，单次仍后台。支持仅已有 Synapse/ColonDB，TopN 仍仅 Synapse。新增 SEED_QUEUE.md。真实 GPU 未运行。


16. 复核后台与串行调度：仅调整 sh/nnunet_common.sh、sh/run_seed_queue.sh 及文档。Conda 探测移入后台；nohup 前忽略 HUP；同项目本机同训练 GPU 标识的队列 flock 互斥；wait 后检查阶段同组残留进程，异常强制停止。模型、Trainer、训练参数、TopN、数据集、原生 CLI 及指标 Python 文件未修改。

17. 取消多种子队列的重复 seed 拒绝逻辑，保留数值范围校验。按运行序号生成独立回执目录，results.tsv 增加 run_index，队列日志增加序号，保留重复种子原顺序。原生训练目录的时间戳/随机后缀及调度、TopN、网络和训练参数不变。

18. 按补充要求以每次实际开始的秒级时间戳命名队列回执目录（seed_种子_YYYYMMDDHHMMSS），不再以运行序号命名；results.tsv 保留序号用于追踪顺序，并新增 run_timestamp。仅同秒已有目录时等待下一个时间戳。原训练权重、日志路径、串行调度、种子、网络及 TopN 不变。

19. 补齐启动溯源：显式 Shell 参数、实际 argv、关键依赖及 GPU/Git 运行环境，配置和测试权重 SHA-256，权重目录旁独立 launch.json/退出状态，首次 config.json 关联启动记录。保留原 Trainer、模型、TopN 和队列机制，避免重复保存整个训练日志。

20. 在实际权重、配置、数据加载及模型权重应用位置添加首次成功/异常日志，区分延迟映射打开、实际 patch 读出与 checkpoint 参数应用；无预训练明确跳过；公共入口缺失/空文件给出原因。仅日志观察，不改变原生加载、模型训练和 TopN 算法。
