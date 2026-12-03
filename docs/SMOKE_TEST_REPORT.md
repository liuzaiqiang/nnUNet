# 冒烟验收报告

当前远程 GitHub 接口可读写源码，但本会话运行容器不能解析 github.com、没有可见 NVIDIA GPU，也没有真实数据或用户 Conda 环境。没有执行完整训练或伪造结果。

| 项目 | Synapse | ColonDB |
|---|---|---|
| 分支与参考版本识别 | PASS | PASS |
| 关键文件静态人工审阅（非全量） | PASS | PASS |
| 原生数据转换 | BLOCKED | BLOCKED |
| Python/Shell 实际语法与导入 | NOT RUN | NOT RUN |
| GPU 实例化/前向/反向 | NOT RUN | NOT RUN |
| 真实数据/短训练/验证 | BLOCKED | BLOCKED |
| checkpoint 保存严格重载/预测 | NOT RUN | NOT RUN |
| 统一指标、染色、PNG 及效率 | NOT RUN | NOT RUN |
| 正式训练准入 | BLOCKED | BLOCKED |

无实测显存、耗时、磁盘空间。七个新入口没有进行服务器执行验证。不得以此报告替代正式验收。

追加：原生数据转换器源码已加入，但真实数据转换仍 BLOCKED；未执行该转换器运行测试。

## 实际执行的独立合成测试（不是模型验收）

使用当前容器 Python 3.13.5，逐字重建 GitHub 文件并用 git hash-object 确认 blob 一致。paths.py=5c89acfd959fa697e703d21663020453d0a5202d，preflight.py=396facdd28ddeca63cf980307aa725c702daba93，stage_native.py=2ff758e044871dd49b79fcbe7ead8db50f4aac93，evaluate_native.py=b391ae6abf9ad2dd23055741c69ff3f24a91d41c。python -m py_compile 对这四个独立文件 PASS。

- paths.py：四级根目录、data/nnUNet_raw、data/nnUNet_preprocessed、pretrained_pth、model_pth、显式覆盖 PASS。
- 三张 16×20 合成 RGB PNG + 0/255 mask（train、val、test 各一）：stage_native.py colondb PASS；RGB 链接、0/1 标签、源文件 SHA256 不变 PASS；拒绝覆盖、拒绝非法 127 标签 PASS。
- preflight.py prepare/train/reserve：固定独立划分通过，划分交叉拒绝，模拟 Plans [64,96] batch=4 的目录命名和 config.json PASS。模拟 Plans 不是实际数据规划。
- evaluate_native.py：完美匹配、单像素间隔 2（各向异性 spacing）、GT 空且有预测、双方空、有效计数 PASS；合成 ColonDB 真实读写 CSV/JSON，已知完美掩膜 Dice=1 HD95=0 PASS。此掩膜不是神经网络预测，不是正式指标。
- Synapse NIfTI 转换、真实数据、GPU、真实模型实例化、正式 Shell 端到端、Overlay 依赖及生成效果、完整 Checkpoint 重载仍未运行或 BLOCKED；当前容器无 SimpleITK 和真实数据，不能宣称完成。其他未执行项目仍按原表 NOT RUN/BLOCKED。
