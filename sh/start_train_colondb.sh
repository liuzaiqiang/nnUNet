#!/usr/bin/env bash
# DATASET_KIND 是数据协议名称，不是 nnU-Net Dataset 编号。具体原生数据集名称通过 NATIVE_DATASET 显式传入，禁止猜测实际服务器编号。
# 当前数据集的逻辑类别决定了标签映射、原生数据格式、源目录、划分和评价协议。ColonDB 是结肠息肉自然图像分割任务，保留已有 train/val/test，RGB 与二值 mask 必须正确配对；不会借用 Synapse 的多类标签或物理 spacing。
DATASET_KIND=colondb
# ACTION 控制准备、训练或预测，所有参数和检查在 nnunet_common.sh 中统一实现。训练、验证、恢复使用同一原生 Trainer。
# 本入口的阶段固定为 train。训练阶段采用原生 Trainer；MODE 可切换训练、恢复、内部验证，正式训练和恢复必须显式授权。权重目录由真实 Plans 及核心超参数组成。 所有长任务通过公共脚本后台执行，终端仅返回日志、PID 与退出状态文件路径。
ACTION=train
# 以脚本真实位置定位共享入口，不依赖当前终端工作目录；通过 bash 启动时无需执行权限。
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/nnunet_common.sh"
