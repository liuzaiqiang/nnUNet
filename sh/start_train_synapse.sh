#!/usr/bin/env bash
# DATASET_KIND 是数据协议名称，不是 nnU-Net Dataset 编号。具体原生数据集名称通过 NATIVE_DATASET 显式传入，禁止猜测实际服务器编号。
# 当前数据集的逻辑类别决定了标签映射、原生数据格式、源目录、划分和评价协议。Synapse 是多器官腹部 CT，外部十八例与十二例严格分离，内部采用 nnU-Net 默认五折；二维网络按切片推理后恢复完整病例空间。
DATASET_KIND=synapse
# ACTION 控制准备、训练或预测，所有参数和检查在 nnunet_common.sh 中统一实现。训练、验证、恢复使用同一原生 Trainer。
# 本入口的阶段固定为 train。训练阶段采用原生 Trainer；MODE 可切换训练、恢复、内部验证，正式训练和恢复必须显式授权。权重目录由真实 Plans 及核心超参数组成。 所有长任务通过公共脚本后台执行，终端仅返回日志、PID 与退出状态文件路径。
ACTION=train
# 以脚本真实位置定位共享入口，不依赖当前终端工作目录；通过 bash 启动时无需执行权限。
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/nnunet_common.sh"
