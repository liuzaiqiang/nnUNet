# 复现变更记录（初步）

1. nnunetv2/paths.py：从无默认环境路径改为源码根上四级共享 data 和 pretrained_pth，保留环境变量优先，模型输出本地。P2。未改网络。新增 paths 单测，未运行。
2. nnunetv2/tests/test_paths.py：隔离旧 unset 场景，新增默认目录断言。未运行。
3. nnunetv2/dataset_conversion/Dataset027_ACDC.py：用 os.fspath 替换错误的 _EnvPath.replace。P1。未运行真实 ACDC。
4. research/preflight.py：新增原生数据格式结构预检、固定 fold 0、plans 参数读取、实验目录及 config。不是原始数据转换器，不证明真实患者级划分。
5. sh/：新增七个入口文件，原生准备、训练/验证/恢复、预测，统一配置和中文注释。没有改动原作者 CI shell。未执行。
6. docs/：记录审计、数据阻塞、配置与命令；尚未完整逐行注释 279 个 Python 文件。
