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
