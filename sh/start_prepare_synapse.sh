#!/usr/bin/env bash
# DATASET_KIND 是数据协议名称，不是 nnU-Net Dataset 编号。具体原生数据集名称通过 NATIVE_DATASET 显式传入，禁止猜测实际服务器编号。
DATASET_KIND=synapse
# ACTION 控制准备、训练或预测，所有参数和检查在 nnunet_common.sh 中统一实现。训练、验证、恢复使用同一原生 Trainer。
ACTION=prepare
# 以脚本真实位置定位共享入口，不依赖当前终端工作目录；通过 bash 启动时无需执行权限。
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/nnunet_common.sh"
