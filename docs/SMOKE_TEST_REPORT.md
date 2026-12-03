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

## 后台 Shell 独立测试

本次对 sh/nnunet_common.sh 与六个启动脚本运行 bash -n，七个文件 PASS。使用隔离临时目录及模拟 Python CLI（没有启动实际 nnU-Net 网络、GPU 或真实数据训练）执行两个数据集的 prepare/train/test 六个入口，以及 resume/validate：全部提交后立即返回、独立 PID/日志/退出码文件正确，正常模拟任务退出码 0。Synapse prepare 模拟长任务在父进程已退出后发送 SIGHUP，仍正常完成；预测模拟退出 17 时评价未执行且退出码记录 17；模拟评价失败退出 19 时退出码记录 19；无 ALLOW_FORMAL_TRAIN=1 的 train/resume 在提交前拒绝。测试的公共脚本 Git blob 为 2e26d2744c410d322eec4b5767bb151bd6be4bf5。以上仅验证 Shell 后台调度及错误传播，真实服务器、GPU、数据及模型验收状态保持不变。

## 本轮补充任务状态

源码静态修改：原生 Synapse 五折、18/12 数量校验、核心超参数目录、恢复/测试元数据校验、默认资源路径和后台安装入口。此前后台合成测试对应旧提交，不自动继承为本轮代码运行 PASS。新安装脚本未在目标服务器执行；实际驱动、pip 求解、CUDA、真实病例训练与测试均 NOT RUN/BLOCKED。全项目逐行至少 200 字注释未完成。

### 本轮实际执行的隔离测试（不含 GPU/真实数据）

当前容器不能直接克隆仓库（DNS 无法解析 github.com）；通过 GitHub 读取后逐字重建并核对 git hash-object。preflight.py=85de152c33770c9131e316b0170cda6bc70dbfb6，crossval_split.py=9c3f61cb12db39e6347f15d78a8381085b3073a0，native_cli.py=f5d1b246710a177afe9369d465b2668f5b19178c，paths.py=afad9192ac3f26fe66d829ee1555adb4eb9de809，install_nnunet.sh=6806b26ff8998c9a5baaad708b34b520661b3c18。四个 Python 文件 py_compile PASS，安装脚本 bash -n PASS。
- 用 30 个占位文件而非真实 NIfTI 验证结构性预检：原生 5 折 (14/4,14/4,14/4,15/3,15/3)，验证覆盖全部十八例且互不重叠，外部十二例分离，fold 5 和旧单折文件拒绝 PASS。
- 用模拟 Plans patch64x96/batch4，reserve 目录、pretrain_none、文件 SHA256 短标识、verify 正确 fold 与错误 fold 拒绝 PASS。
- paths 默认项目上四级、data/nnUNet_raw、data/nnUNet_preprocessed、pretrained_pth、项目本地 model_pth、绝对路径和显式环境覆盖 PASS。
- 公共 shell 去除纯注释和空行后的代码文本 FNV-1a（Unicode 字符）=0x1356f81，与 GitHub 提取结果一致；该代码 bash -n PASS。使用六个等价的三行启动入口与模拟 Python CLI、模拟预处理目录/模型文件，六项后台提交、fold 日志命名、退出状态 PASS；并非完整安装或真实 Python 原生 CLI 调用测试。
- install_nnunet.sh 使用明确不存在的 CONDA_BASE 验证 nohup 启动、日志/PID、失败 exitcode=1，PASS；未实际下载、创建或修改 Conda 环境。真实 CUDA、依赖安装和模型验收仍 NOT RUN/BLOCKED。
- 学习指南 NNUNET_MODEL_GUIDE.md 共 7774 个汉字（不含其他字符）。七个原有 Shell 核心参数已补充中文说明，但项目全部 Python/其他代码逐行至少 200 字注释未完成，不计为 PASS。

## TopN 与 Conda 自动激活本轮测试

- 静态核对 EMCAD 参考提交中的候选排名、完整指标调用、manifest 与淘汰机制；核对 nnU-Net 原生 train_step、validation no_grad、epoch end、predictor 的 eval/inference_mode 和 checkpoint 载入流程。
- 当前容器 GitHub DNS 不可用；从已暂存远程 observer 源码重建纯榜单部分（FNV-1a af41b2d1）及 snapshot 方法（FNV-1a 1bac36b3），核对逐字符哈希一致；对这两个片段执行 py_compile 和隔离测试，不声称整个源码已经执行。
- 7轮模拟：阈值、严格末位、持平、外部 score/epoch 注入拒绝、模拟推理失败不改变入榜（NA）、最多2个活动权重、历史记录、正常恢复、回滚归档 PASS。
- 300轮模拟：N=6，26次模拟完整观察，最终榜单与全部入榜历史按内部 Dice/epoch 排序前6完全一致，权重数6，PASS。
- CPU Conv2d+BatchNorm2d+SGD 小网络：真实 torch.save .pth 后使用 weights_only=True 读取，参数及缓冲区、训练模式、梯度、动量及 PyTorch RNG 状态未改变，PASS。未执行真实 nnU-Net 预测。
- 新增 nnunetv2/tests/test_topn_observer.py 便于目标环境复测；真实完整12病例的推理、实际 .pth 原生 predictor 载入、GPU 峰值显存、全分支 Shell 端到端和 Conda 激活均未在用户服务器执行。正式 GPU 验收依然 BLOCKED/NOT RUN。

## Synapse 专属 TopN 范围回归检查

本轮重新检查 Shell、Trainer、观察器、预检配置和运行文档。将修改后的名称及标签判定函数重建在隔离容器，实际执行 9 个正负例通过（包括 Synapse、ColonDB、ACDC、BTCV、ISIC、BUSI、伪造名称和错误标签）。对 Shell 范围分支执行 8 个组合测试通过：仅 Synapse train/resume 可启用，Synapse validate/test/prepare 和其他数据集均强制禁用，即使环境中预设 TOPN_ENABLED=1。以上为提取逻辑测试及远程源码静态核对；整项目和真实 GPU 端到端未运行。未修改其他数据集的训练流程，也未删除服务器既有训练产物。

## 多种子串行队列本轮验证

- 容器逐字重建新队列 sh/run_seed_queue.sh，git hash-object 与远程候选 blob 34b517f54c8c65a63cda72b3e1fc7d244da8f460 一致；bash -n PASS。
- 使用模拟单次训练/测试入口和真实 nohup/setsid/wait/receipt，三个 seed（0、2222、3407）train/test 严格串行及 RUN_DIR 对应、评价 summary 检查 PASS；模拟失败17默认停止、CONTINUE_ON_ERROR=1 继续且总退出1、成功退出但缺 final 拒绝（4）、重复/非法 seed 和 ACDC 拒绝 PASS。此为队列与模拟入口测试，不是实际 common worker 或 GPU 端到端测试。
- 逐字重建 research_seed.py，blob aadd0e6e3c5e5bed0f93289366bc510a7863f65d，py_compile PASS。实际 CPU Python/NumPy/PyTorch Conv2d 初始权重相同 seed 相同、不同 seed 不同，训练/验证增强器派生列表稳定且分离，边界检查 PASS。实际 CUDA 和增强多进程随机性未验收。
- 修改后的公共 Shell、原生 CLI、Trainer、preflight 接线静态核对，完整项目/真实 Conda/GPU/数据/训练和预测仍 NOT RUN/BLOCKED。未启动正式训练。


## 后台与串行调度复核

- 最终 queue 文件 git hash-object=1786e911d6de9d8fcaab59bf5b601e2728845e56。远程 common 去除纯注释和空行后的 FNV-1a=0x32b3da3c，与隔离容器重建脚本一致。两文件 bash -n PASS。
- 联动 common 执行代码、等价启动 wrapper 和模拟 Python CLI：Synapse/ColonDB 单次 train/test 后台返回约0.013–0.015秒，PID、独立日志、退出状态正确；ColonDB 继承无效 TopN 配置不触发 TopN。三种子真实 nohup/setsid/exec/wait 调度的18个训练、预测、评价起止事件完全串行，队列退出0。此组在 HUP 加固前完成，其他加固已生效。
- 最终 queue 模拟阶段回归：训练失败默认停止17，继续模式最终1，测试失败19，缺 final 拒绝4，同项目同 GPU 重复拒绝7而另一 GPU 可运行，同组残留进程即使继续模式也停止6，PASS。
- 最终 common 执行代码测试：后台返回即发送 HUP 仍成功（约0.013秒返回）；模拟 Conda info 需1秒但提交约0.012秒返回，后台激活及退出0，PASS。
- 上述为 Shell 调度、模拟 CLI 和模拟 Conda，不是 GPU 或真实数据训练验收；完整 nnU-Net 端到端未运行。

## 重复种子队列范围回归

按补充要求取消重复 seed 拒绝；此前拒绝重复的历史测试仅适用于旧提交。将修改后的参数校验和队列主循环原样重建，使用模拟 run_stage、独立临时 RUN_DIR 及测试回执执行 bash -n 与回归测试。2222 2222 3407 2222 四次、0 0 0 三次均 PASS，输入顺序、run_index、训练目录及测试目录独立且匹配；4294967296 在启动任何阶段前被拒绝。此为修改片段及模拟阶段测试，非完整远程脚本或真实 GPU 训练端到端验收。

## 秒级时间戳命名回归

将新队列的目录生成代码原样复制到临时 Bash 测试中，连续三次 SEED=2222（无训练等待），实际生成三个不同的 seed_2222_YYYYMMDDHHMMSS 目录，通过数量与名称检查；同秒冲突分支正常等待下一秒。此测试仅覆盖目录命名片段，未运行真实训练或完整队列。

## 启动溯源验证

隔离 CPU 环境实际执行新增 launch_metadata.py：py_compile 通过；相同 JSON 双写、中文和空格及等号参数、seed=0、精确 argv、测试权重 SHA-256、原 config 不被修改、Git/GPU 可选探测缺失不阻塞记录均通过。没有执行真实 GPU 训练、推理或完整数据集验收。后续 Shell 联动检查单独记录。

公共 Shell 去除注释及空行的执行代码 FNV-1a=0x022fbfcb，与隔离容器重建版本一致，bash -n PASS。新增 Python 文件 git hash-object=6e15bcfdd52b77507fcb2f048a8e0b1de2b81425，与远程 blob 一致。通过实际后台 worker 与模拟原生 CLI 联动验证 Synapse/ColonDB 的 train/test、Synapse prepare 均生成启动记录；训练/测试双写 JSON 一致、退出状态一致、实际测试参数及权重哈希正确、首次训练配置未覆盖、非 Synapse 不记录其他 TopN 参数。模拟预测失败19仍保留 JSON 和本地退出状态，PASS。一次长测试工具超时中断，未将其中的模拟训练失败场景计为通过；早期缺少权重的测试失败仅有原始日志和退出码，符合设计。真实 GPU、完整队列和 Conda 环境未运行。

## 实际文件加载状态验证

- 隔离容器逐字重建 load_diagnostics.py，git hash-object=b6929efa429a875444791f73210f44612dc98b26；py_compile PASS。实际 JSON、NPY mmap、NPZ 读取，重复成功一次、失败两次均输出、原异常保留，实际 PyTorch Linear state_dict 应用及维度不匹配不误报成功，PASS。
- 逐字重建 load_pretrained_weights.py，git hash-object=83bdac556ea8ceb0f4ffd0095455bd4424c516c3；py_compile PASS。实际 CPU PyTorch 小网络 + Safetensors 文件（隔离测试以 safetensors.torch.load_file 替代完整 nnU-Net checkpoint 读取依赖，路径/DDP 依赖使用 stub）：兼容非分割层权重确实迁移，分割层未改，重复成功仅一次，尺寸不匹配、损坏文件、缺失文件均失败且不误报 applied，PASS。
- 公共 Shell 执行代码去注释空行 FNV-1a=0xdc798fc4 与本地重建一致，bash -n PASS；实际函数检查缺失及空文件返回2并打印路径原因、非空文件通过而不提前打印 LOAD_OK，PASS。
- 其余调用位置源码静态审查；本轮未运行完整 nnU-Net checkpoint 解码、恢复训练/预测、真实 Synapse/ColonDB、GPU 多进程或 TopN 端到端。容器缺少 batchgenerators、SimpleITK 等依赖，真实训练不得标记已验收。
