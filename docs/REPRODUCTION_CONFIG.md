# 复现配置（初步）

Python >=3.11；torch>=2.1.2,!=2.9.*；dynamic-network-architectures>=0.4.4,<0.5；acvl-utils>=0.2.8,<0.3；其他依赖以 pyproject.toml 为准。独立环境 pip install -e .，不修改 EMCAD 环境。
原生 Trainer 1000 epoch，LR 0.01，WD 3e-5，SGD Nesterov momentum 0.99，PolyLR，深监督，250/50 次训练/验证迭代。2d 的 batch、patch、spacing、网络层数均由 Plans 决定。固定 224×224 的受控比较应另建实验配置，不可称为原生配置。
默认随机初始化，官方预训练为可选；相对 PRETRAINED_WEIGHT 从上四级 pretrained_pth 解析。未核实真实权重和 hash。新增训练 SEED（默认2222），控制主进程 Python、NumPy、PyTorch/CUDA 初始化并派生原生增强器的 NumPy worker seeds；仍保留原生非确定性多进程增强及 cuDNN 策略，不保证逐位确定性；尚未完成真实多种子训练。
Synapse 默认使用原生五折中的 fold 0（可指定 0..4），18/12 外部分离；ColonDB 固定已有 fold 0；原生计划阶段包含 imagesTr 中训练和验证候选；不包含 imagesTs。如果要求验证完全不参与规划统计，需另行审计。默认 best 权重按验证 EMA pseudo Dice。预测默认保留 TTA；可预先固定 DISABLE_TTA=1。独立指标实现见下文；速度统计未实现。

新增独立评价：research_v1_nonbackground_undefined_excluded，按病例-类别等权宏平均；HD95 双向表面距离池化百分位，ASSD 池化平均；connectivity=1；空类别和空表面用 null 表示未定义，另计有效/缺失数量。MAE 当前为离散二值掩膜 MAE，不等于概率 MAE。测试 PNG 可选，需 segmentation-mask-overlay==0.3.4。不可把这一协议与历史 EMCAD 空类/像素距离口径直接混用。

核心参数目录按 EMCAD 的稳定参数在前、时间后缀在后模式，增加 Trainer、SGD、预训练 SHA256 短标识与 fold；真实 patch/batch 从 Plans 读取。随机初始化时 pretrain_none。配置文件仍记录完整权重 SHA256、划分和 Plans 哈希。安装方案见 sh/install_nnunet.sh。

新实验输出路径增加 seed_实际种子，config.json 记录 seed 与 seed_policy。恢复时读取旧 config（显式指定不一致时拒绝），旧版没有 seed 的实验仍可不指定 seed 恢复/测试；未保存完整 RNG 或增强队列状态，不保证断点恢复与不间断训练逐位相同。
