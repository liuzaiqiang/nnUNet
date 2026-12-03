#!/usr/bin/env bash
# 本脚本由六个公开入口 source，保持 nnU-Net 原生 CLI；不修改网络、损失或训练策略。
set -euo pipefail
# 公共脚本被公开入口 source；后台任务则以内部参数重新执行本文件。使用独立 Bash 进程监督完整流程，避免只后台化 Python 而遗漏转换、评价及绘图。
BACKGROUND_WORKER=0
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  [[ $# == 4 && "$1" == --nnunet-background-worker ]] || { echo '[ERROR] 请使用 sh/start_*.sh 启动' >&2; exit 2; }
  BACKGROUND_WORKER=1
  JOB_LOG_FILE="$2"
  DATASET_KIND="$3"
  ACTION="$4"
  JOB_EXIT_FILE="${JOB_LOG_FILE%.log}.exitcode"
  JOB_PID_FILE="${JOB_LOG_FILE%.log}.pid"
  JOB_LAUNCH_FILE="${JOB_LOG_FILE%.log}.launch.json"
  JOB_RECORD_DIR=""
  # EXIT trap 保存整个后台流程的真实退出码（包含预检、预处理、Python 和评价失败），不把 nohup 成功启动当成训练成功。
  finish_background_job() {
    local rc="$1"
    printf '[END] %s exit_code=%s\n' "$(date -Is)" "$rc"
    if ! printf '%s\n' "$rc" > "${JOB_EXIT_FILE}.tmp" || ! mv -f -- "${JOB_EXIT_FILE}.tmp" "$JOB_EXIT_FILE"; then
      echo '[ERROR] 无法保存退出状态，请检查日志目录' >&2
    fi
    # 在权重/测试目录旁保留本次任务退出状态，原始 config.json 不覆盖。
    if [[ -n "$JOB_RECORD_DIR" && -d "$JOB_RECORD_DIR" ]]; then
      if ! printf 'ended_at=%s\nexit_code=%s\n' "$(date -Is)" "$rc" > "$JOB_RECORD_DIR/exit_status.txt.tmp" ||
         ! mv -f -- "$JOB_RECORD_DIR/exit_status.txt.tmp" "$JOB_RECORD_DIR/exit_status.txt"; then
        echo '[ERROR] 无法保存本地退出状态' >&2
      fi
    fi
  }
  trap 'finish_background_job "$?"' EXIT
  printf '[START] %s worker_pid=%s\n' "$(date -Is)" "$$"
fi
# PROJECT_DIR 根据脚本位置解析，因此从其他目录启动也不会错读相对路径。
# 参数详解：项目根目录由公共脚本自身的位置确定，不受当前终端所在目录影响。这个参数是公共资源、日志和模型结果三类路径的共同起点；将项目复制到其他服务器后只要保持目录层级约定即可使用。不要把 sh 目录当作项目根，也不要写死用户家目录，否则不同机器启动时容易读错数据。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
# SHARED_ROOT 与 EMCAD 的 PROJECT_DIR/../../../../ 完全同一层级；允许显式覆盖各根目录。
# 参数详解：共享资源根是项目根目录的第四级父目录，和参考 EMCAD 的路径定义一致。向上移动的是四个目录层级，而不是文件路径的四个字符。移动项目位置会改变解析结果，执行前应核对实际目录布局；在四级父目录没有 data 或 pretrained_pth 时，不能把缺失资源误认为空数据集。
SHARED_ROOT="$(cd "$PROJECT_DIR/../../../.." && pwd)"
# DATA_ROOT 指向公共原始数据的父目录，转换后的原生格式放独立子目录，不覆盖 EMCAD 数据。
# 参数详解：公共原始数据的统一父目录，默认位于 SHARED_ROOT/data。允许在启动前显式传入 DATA_ROOT 适配其他磁盘。它不是 nnU-Net 的实际 imagesTr 目录；原生格式数据放在 nnUNet_raw 子目录，预处理缓存独立放在 nnUNet_preprocessed，以免转换覆盖 EMCAD 数据。
DATA_ROOT="${DATA_ROOT:-$SHARED_ROOT/data}"
# PRETRAINED_DIR 仅作为可选预训练权重的查找根目录；原生 nnU-Net 默认从头训练。
# 参数详解：预训练参数文件的公共查找目录，默认 SHARED_ROOT/pretrained_pth。只有显式传入 PRETRAINED_WEIGHT 时才会使用它，不会自动扫描目录或按文件名猜测权重。nnU-Net 原生训练从头初始化；随意加载其他任务的权重可能改变比较的训练条件，因此必须记录来源和哈希。
export PRETRAINED_DIR="${PRETRAINED_DIR:-$SHARED_ROOT/pretrained_pth}"
# nnUNet_raw 是原生 dataset.json/imagesTr/labelsTr/imagesTs 数据目录，不是 NPZ/H5 目录。
# 参数详解：nnU-Net 官方原生数据根路径，包含 DatasetXXX_Name/dataset.json、imagesTr、labelsTr、imagesTs 等目录。这个环境变量会被原生规划器及预测器读取。它不等于 EMCAD 的 NPZ/H5 目录，不能通过简单改名代替 NIfTI 或 PNG 格式转换。
export nnUNet_raw="${nnUNet_raw:-$DATA_ROOT/nnUNet_raw}"
# nnUNet_preprocessed 是官方 fingerprint、plans、采样位置和预处理缓存目录，所有运行共享同一版本。
# 参数详解：预处理缓存根路径，保存数据指纹、官方 plans、splits_final.json 和训练采样使用的缓存。训练阶段应读取同一份规划和划分；重新运行预处理会影响实验输入，不能在旧训练仍执行时修改共享缓存。不要把测试病例放进 imagesTr 来便利验证。
export nnUNet_preprocessed="${nnUNet_preprocessed:-$DATA_ROOT/nnUNet_preprocessed}"
# OUTPUT_ROOT 是本项目独立训练结果根，和原始数据完全分离。
# 参数详解：训练结果写入本项目 model_pth，和共享输入资产严格区分。这是输出根而不是预训练输入目录。实际训练目录会继续拼接数据集、Trainer、配置、真实 patch、batch、epoch、优化器、学习率、预训练哈希和 fold，最后增加唯一时间标识，避免不同实验覆盖。
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/model_pth}"
# 两个服务器环境配置开关：可在此修改默认值，亦可在启动命令前临时指定；安装环境名称默认 nnunet，不借用 TransUNet/EMCAD。
# 若没有显式配置 CONDA_BASE，优先尝试下方默认路径；不存在时从当前 CONDA_EXE 或 conda 自动定位实际 base。
# Conda 自动发现移到实际后台 worker；启动器不运行可能耗时的 conda info。

# PYTHON_BIN 默认取激活环境后的 python，若显式覆盖，请确保它属于期望的环境。
# 参数详解：指定真正执行 nnU-Net 的 Python 解释器，默认采用已经激活的 Conda 环境中的 python。启动前使用 conda activate nnunet；必要时可提供解释器绝对路径。后台进程继承启动时的环境，不会因为退出 SSH 自动切换 Python，导入检查将拒绝其他 nnU-Net 工作树。
PYTHON_BIN="${PYTHON_BIN:-python}"
# GPU 选择由调用者指定；物理 GPU 经过 CUDA_VISIBLE_DEVICES 映射为逻辑设备。
# 参数详解：指定物理 GPU 对进程的可见顺序。例如设置为 1 时，物理第二张卡在 PyTorch 中通常映射成 cuda:0。该变量并不限制显卡功率，也不自动启动多卡分布式训练。当前入口采用单卡原生配置，需结合 nvidia-smi 核对资源占用。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 关闭用户 site-packages 避免旧 nnU-Net 抢占本分支的模块。
# 参数详解：设置为 1 防止用户级 site-packages 的旧依赖污染独立 Conda 环境。这项设置不改变网络结构和数值算法，目的是确保导入路径可追踪。仍应使用 pip check 及实际导入位置确认依赖，不能把此变量理解为完整环境隔离。
export PYTHONNOUSERSITE=1
# Python 日志即时写入文件，便于 tail -f 观察后台阶段及报错。
# 参数详解：启用 Python 非缓冲输出，便于后台日志及时显示 epoch、异常和阶段状态。不会改变随机种子或模型预测结果。某些第三方库仍可能有独立缓冲机制，因此日志短暂无输出不能直接判定进程停止；还需查看 PID、GPU 和退出码。
export PYTHONUNBUFFERED=1
# 2d 为本次拟采用的单模型配置；官方允许其他配置，但不同配置不得直接混为相同实验。
# 参数详解：官方模型配置名，当前科研入口仅允许 2d，以便与二维 EMCAD 比较。2d 指训练网络处理二维 patch，而不是将三维病例的所有评价拆成独立图片。patch 尺寸和 batch 由官方 Plans 决定；不应把 EMCAD 的 224 或 batch16 强制写入原生配置。
CONFIG="${CONFIG:-2d}"
# 默认 Trainer 使用原作者 1000 epoch、SGD、PolyLR、深监督；不以 EMCAD 的 AdamW/224 强制替换。
# 参数详解：使用原作者默认 nnUNetTrainer，控制优化器、训练轮次、损失、增强、深监督及验证策略。当前代码固定该类，不允许通过目录名冒充另一个 Trainer。默认 1000 epoch、SGD、PolyLR 及初始学习率 0.01，具体实现以原始 Python 类为准。
TRAINER=nnUNetTrainer
# 官方 plans 标识与预处理缓存关联；本轮不允许替换为其他 planner 的 plans。
# 参数详解：指定官方 nnUNetPlans 规划文件标识，关联网络拓扑、patch 大小、batch、spacing 及缓存。修改 plans 可能实际改变网络和训练资源需求，必须建立新实验记录。这里固定官方计划名称，参数不是 Shell 中随意设定的常量。
PLANS=nnUNetPlans
# Synapse 原作者五折交叉验证，默认第一折，可显式选择 0..4；ColonDB 保留固定已有划分，禁止 all 或越界随机回退。
# 参数详解：选择病例级交叉验证折号。Synapse 保留外部 18/12，原作者五折 seed=12345，仅在 18 例中抽取内部验证；默认 0，可设置 1 到 4。ColonDB 仍使用既有固定划分，只允许 0。不要使用 all，因为它会让训练和内部验证共用病例。
export FOLD="${FOLD:-0}"
if [[ "$DATASET_KIND" == synapse ]]; then
  [[ "$FOLD" =~ ^[0-4]$ ]] || { echo 'Synapse FOLD must be 0..4' >&2; exit 2; }
else
  [[ "$FOLD" == 0 ]] || { echo 'ColonDB FOLD must be 0' >&2; exit 2; }
fi
# 预处理进程数只影响资源使用，不直接改变网络结构；较小默认值保护 CPU 内存。
# 参数详解：准备和预测阶段的进程数量，默认 2，用来控制 CPU 并行、内存与数据读写压力。它不等于 PyTorch batch size，也不直接设置原生训练数据增强进程。增加数值未必更快，磁盘、CPU、内存都可能成为瓶颈，资源紧张时应先保持默认。
WORKERS="${WORKERS:-2}"
# 默认不加载预训练权重。相对路径仅在明确指定时从共享预训练根目录解析。
# 参数详解：可选预训练文件名或绝对路径。空字符串表示原生随机初始化；相对文件名从公共 PRETRAINED_DIR 解析，绝对路径直接使用。加载前校验文件存在并记录 SHA256，恢复训练或验证应从 RUN_DIR 中读取已生成 checkpoint，而非重新加载预训练。
PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-}"
# 原生 best 为验证集 EMA pseudo Dice 选择；最终测试必须预先固定权重而非挑选测试指标。
# 参数详解：测试阶段明确选择已经生成的 checkpoint 文件，默认原生 checkpoint_best.safetensors；也支持 final 或旧版本 pth。best 的依据是内部验证 EMA pseudo Dice，并非外部测试表现。论文实验应预先固定选择标准，不得测试后反复切换挑最高指标。
CHECKPOINT_NAME="${CHECKPOINT_NAME:-checkpoint_best.safetensors}"
# 默认保留原作者 mirroring TTA；可在实验前显式设置 DISABLE_TTA=1，不能事后按测试指标挑选。
# 参数详解：0 保留原作者的镜像测试时增强，1 显式关闭。它影响推理次数、耗时及预测数值，不会改变已训练权重。进行定量比较必须说明 TTA 设置，不能只给效果最好的结果；不同 TTA 状态的速度统计也不应直接混用。
DISABLE_TTA="${DISABLE_TTA:-0}"
# 指标默认在测试预测完成后独立计算；0 只做原生预测，不计算指标。禁止根据测试指标切换模型或重新选择权重。
# 参数详解：1 表示预测成功后自动执行独立评价脚本，0 表示只保存原生预测。评价读取固定的 labelsTs，不影响训练、模型选择或网络权重。评价失败会由后台监督进程记录非零退出码，不能将预测成功误认为全部指标已经生成。
EVALUATE="${EVALUATE:-1}"
# SAVE_PNG=1 将为所有测试病例逐切片绘制论文叠加图及 FP/FN，可能明显增加磁盘和耗时。默认只生成真实无损预测和 CSV/JSON。
# 参数详解：1 表示额外输出每个病例逐切片叠加图、原始标签和误差图，0 默认关闭以控制磁盘空间与绘图时间。此项不改变原始预测。生成论文图时应固定同一病例与切片、颜色和展示设置，避免根据模型效果挑选有利样本。
SAVE_PNG="${SAVE_PNG:-0}"
# 概率文件较大，默认关闭；开启时仍保存原始预测标签图。
# 参数详解：1 额外保存原生预测概率文件，0 只保留离散预测。概率文件可能远大于标签图，占用更多磁盘空间。当前独立评价的 MAE 是二值掩膜计算的 hard MAE，不会因为打开该开关自动变成概率 MAE。
SAVE_PROBABILITY="${SAVE_PROBABILITY:-0}"
# MODE=validate 或 resume 复用原先的 RUN_DIR；新建训练默认 train。
# 参数详解：训练入口的运行模式，train 创建独立实验，resume 继续已有训练，validate 使用内部验证集评估选定权重。后两者必须指定 RUN_DIR；它们不创建新的训练参数目录，也不会自动采用其他目录的权重。外部测试由 test 入口单独执行。
MODE="${MODE:-train}"
# 新训练默认使用 2222，队列逐个覆盖；恢复或测试未指定时读取原实验 config。实验 seed 不改变原作者五折 seed=12345。
if [[ "$ACTION" == train && "$MODE" == train ]]; then
  export SEED="${SEED:-2222}"
else
  export SEED="${SEED:-}"
fi
if [[ -n "$SEED" ]]; then
  [[ "$SEED" =~ ^(0|[1-9][0-9]{0,9})$ ]] && (( SEED <= 4294967295 )) || { echo 'invalid SEED (0..4294967295)' >&2; exit 2; }
  export PYTHONHASHSEED="$SEED"
fi
# 队列专用内部同步开关：公开脚本仍默认 nohup；队列自身已后台运行，内部 exec 同一个 worker 让 wait 获得真实退出码。
QUEUE_SYNC="${NNUNET_QUEUE_SYNC:-0}"
[[ "$QUEUE_SYNC" =~ ^[01]$ ]] || exit 2
if [[ "$QUEUE_SYNC" == 1 ]]; then
  : "${QUEUE_RECEIPT_DIR:?queue requires private receipt directory}"
  test -d "$QUEUE_RECEIPT_DIR"
fi
# 防止尚未验收的入口误启动长训练，正式运行需显式确认；不代表已通过冒烟测试。
# 参数详解：保护开关默认 0，避免未验收时误启动千轮长训练。只有完成真实数据、模型、GPU 验证且明确授权后设置为 1。该开关只是运行许可，不是通过科研验收的证明；恢复训练同样要求许可，数据准备和测试不受该训练保护开关限制。
ALLOW_FORMAL_TRAIN="${ALLOW_FORMAL_TRAIN:-0}"
# 本分支默认数据集编号是约定值，不是作者公布的 BTCV 编号。已有其他编号时可显式覆盖。
if [[ "$DATASET_KIND" == synapse ]]; then
  # 参数详解：原生数据集目录名，801 Synapse 和 802 ColonDB 是本分支约定编号，非原作者指定的公开数据集 ID。可显式覆盖成已审计的 DatasetXXX_Name。不要将不同数据映射到相同编号；官方查找器可能因此无法唯一定位目录。
  NATIVE_DATASET="${NATIVE_DATASET:-Dataset801_Synapse}"
else
  # 参数详解：原生数据集目录名，801 Synapse 和 802 ColonDB 是本分支约定编号，非原作者指定的公开数据集 ID。可显式覆盖成已审计的 DatasetXXX_Name。不要将不同数据映射到相同编号；官方查找器可能因此无法唯一定位目录。
  NATIVE_DATASET="${NATIVE_DATASET:-Dataset802_ColonDB}"
fi
# 清单默认也在上四级公共 data 内；实际 NIfTI 清单需提前准备，禁止猜测病例编号和标签映射。
# 参数详解：默认读取上四级 data/Synapse/nnunet_manifest.json。该文件需要列出真实 30 个病例、图像和标签路径，18 个标 train、12 个标 test；不额外标 val。原生五折由官方函数生成。只有 NPZ/H5 时不能虚构 CT HU 或物理空间来生成清单。
SYNAPSE_MANIFEST="${SYNAPSE_MANIFEST:-$DATA_ROOT/Synapse/nnunet_manifest.json}"
# 参数详解：默认读取上四级 data/polyp/target/ColonDB，按参考 EMCAD 已经准备的 train/val/test 目录转换。每个目录必须有 images 和 masks，且 ID 一一对应。该路径不会覆盖原数据；转换器检查重复 ID、解码图像及标签值，但仍需审计视频级泄漏。
COLONDB_SOURCE="${COLONDB_SOURCE:-$DATA_ROOT/polyp/target/ColonDB}"
[[ "$NATIVE_DATASET" =~ ^Dataset[0-9]{3}_[A-Za-z0-9_-]+$ ]] || { echo 'invalid NATIVE_DATASET' >&2; exit 2; }
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "$CONFIG" == 2d ]] || { echo '本轮入口仅允许 2d；其他配置需要独立审计' >&2; exit 2; }
# TopN 仅 Synapse 训练/恢复可用；其他数据集无条件关闭，忽略所有 TopN 环境变量。
if [[ "$DATASET_KIND" == synapse && "$ACTION" == train && "$MODE" != validate ]]; then
  # TopN 只作用于 Synapse 训练/恢复；0 完全关闭额外外部测试，1 启用动态前 N。原生 checkpoint_best/latest/final 不受影响。
  # 排名使用内部验证本轮 mean_fg_dice（pseudo Dice），与外部完整病例 Dice 不同；外部指标只用于观察和命名。
  export TOPN_ENABLED="${TOPN_ENABLED:-1}"
  # 默认保留 6 个候选；榜单满后仅严格超过末位内部 Dice 才能入榜，持平不淘汰早期权重。N 不包括原生 checkpoint。
  export TOPN_SIZE="${TOPN_SIZE:-6}"
  # 阈值使用百分数 0..100。内部 patch pseudo Dice 和 EMCAD 体级 Dice 口径不同，默认 0，不照搬 84.10。
  export TOPN_DICE_THRESHOLD="${TOPN_DICE_THRESHOLD:-0}"
  # 完整外部推理在独立进程执行，cuda 默认；若同卡显存不足，可指定独立物理卡 TOPN_GPU=1 或 TOPN_DEVICE=cpu。
  export TOPN_DEVICE="${TOPN_DEVICE:-cuda}"
  export TOPN_GPU="${TOPN_GPU:-}"
  # 独立进程预处理、导出并行度默认 1，减轻训练数据增强进程同时占用 CPU/RAM 的压力。
  export TOPN_WORKERS="${TOPN_WORKERS:-1}"
  # 默认与独立测试相同的镜像 TTA；固定实验配置，禁止依据外部测试结果更改。
  export TOPN_DISABLE_TTA="${TOPN_DISABLE_TTA:-$DISABLE_TTA}"
  [[ "$TOPN_ENABLED" =~ ^[01]$ ]] || { echo 'TOPN_ENABLED must be 0 or 1' >&2; exit 2; }
  if [[ "$TOPN_ENABLED" == 1 ]]; then
    [[ "$TOPN_SIZE" =~ ^[1-9][0-9]*$ && "$TOPN_WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo 'invalid TopN size/workers' >&2; exit 2; }
    [[ "$TOPN_DICE_THRESHOLD" =~ ^[0-9]+([.][0-9]+)?$ && "$TOPN_DISABLE_TTA" =~ ^[01]$ ]] || { echo 'invalid TopN threshold/TTA' >&2; exit 2; }
    [[ "$TOPN_DEVICE" == cuda || "$TOPN_DEVICE" == cpu ]] || { echo 'invalid TOPN_DEVICE' >&2; exit 2; }
    [[ -z "$TOPN_GPU" || ( "$TOPN_DEVICE" == cuda && "$TOPN_GPU" =~ ^[0-9]+$ ) ]] || { echo 'invalid TOPN_GPU' >&2; exit 2; }
  fi
else
  export TOPN_ENABLED=0
fi
# 长任务默认后台执行。父进程只完成轻量检查、创建独立日志及启动 worker；实际数据转换、模型训练和预测全部在 nohup 子进程内。
# 每次运行均保留唯一日志、PID 和最终退出码。PID 是监督整个流程的 Bash 进程，而不是某个 Python 子进程或 GPU 编号。
if [[ "$BACKGROUND_WORKER" == 0 ]]; then
  case "$ACTION" in
    prepare|test) JOB_MODE="$ACTION" ;;
    train)
      case "$MODE" in train|resume|validate) JOB_MODE="$MODE" ;; *) echo '[ERROR] MODE 必须为 train/resume/validate' >&2; exit 2;; esac
      if [[ "$MODE" != validate && "$ALLOW_FORMAL_TRAIN" != 1 ]]; then
        echo '[ERROR] 尚未授权正式训练/恢复：需要 ALLOW_FORMAL_TRAIN=1' >&2; exit 2
      fi
      ;;
    *) echo '[ERROR] 未知 ACTION' >&2; exit 2;;
  esac
  if [[ "$ACTION" == test || ( "$ACTION" == train && "$MODE" != train ) ]]; then
    : "${RUN_DIR:?请设置原训练 RUN_DIR}"
    test -d "$RUN_DIR" || { echo "[ERROR] RUN_DIR 不存在: $RUN_DIR" >&2; exit 2; }
  fi
  command -v nohup >/dev/null
  mkdir -p "$PROJECT_DIR/logs"
  JOB_LOG_FILE="$(mktemp "$PROJECT_DIR/logs/${NATIVE_DATASET}_${JOB_MODE}_fold${FOLD}_seed${SEED:-stored}_$(date +%Y%m%d%H%M%S)_XXXXXXXX.log")"
  JOB_PID_FILE="${JOB_LOG_FILE%.log}.pid"
  JOB_EXIT_FILE="${JOB_LOG_FILE%.log}.exitcode"
  # stdin 使用 /dev/null，stdout/stderr 直接进入日志；nohup 忽略终端挂断信号，退出 Xshell 不会因 SIGHUP 结束任务。
  if [[ "$QUEUE_SYNC" == 1 ]]; then
    printf '%s\n' "$JOB_LOG_FILE" > "$QUEUE_RECEIPT_DIR/job.log.path"
    printf '%s\n' "$JOB_EXIT_FILE" > "$QUEUE_RECEIPT_DIR/job.exit.path"
    printf '%s\n' "$$" > "$JOB_PID_FILE"
    # exec replaces the launcher with its actual worker. The queue can wait for the true child, no log scraping/PID polling.
    exec bash "$PROJECT_DIR/sh/nnunet_common.sh" --nnunet-background-worker "$JOB_LOG_FILE" "$DATASET_KIND" "$ACTION" </dev/null >>"$JOB_LOG_FILE" 2>&1
  fi
  # 父进程先忽略 HUP，子进程继承忽略状态，消除 fork 到 nohup 生效前的短暂挂断窗口。
  trap '' HUP
  nohup bash "$PROJECT_DIR/sh/nnunet_common.sh" --nnunet-background-worker "$JOB_LOG_FILE" "$DATASET_KIND" "$ACTION" </dev/null >>"$JOB_LOG_FILE" 2>&1 &
  JOB_PID=$!
  printf '%s\n' "$JOB_PID" > "$JOB_PID_FILE"
  printf '[SUBMITTED] 后台任务已提交（不代表模型或预检已成功）\nPID=%s\nLOG_FILE=%s\nPID_FILE=%s\nEXIT_FILE=%s\n' "$JOB_PID" "$JOB_LOG_FILE" "$JOB_PID_FILE" "$JOB_EXIT_FILE"
  printf '查看日志: tail -f %q\n' "$JOB_LOG_FILE"
  exit 0
fi
# 在后台监督进程中自动激活指定环境；错误进入日志并记录非零退出码，不回落到错误的 Python。
# 仅记录科研参数，不转储整个环境（避免泄露令牌或密码）。激活失败也可从日志检查请求值。
LAUNCH_KEYS=(PROJECT_DIR SHARED_ROOT DATA_ROOT nnUNet_raw nnUNet_preprocessed OUTPUT_ROOT PRETRAINED_DIR
  DATASET_KIND NATIVE_DATASET ACTION MODE CONFIG TRAINER PLANS FOLD SEED PYTHONHASHSEED
  WORKERS nnUNet_n_proc_DA nnUNet_compile CUDA_VISIBLE_DEVICES PYTHON_BIN CONDA_BASE CONDA_ENV_PREFIX CONDA_PREFIX
  SYNAPSE_MANIFEST COLONDB_SOURCE PRETRAINED_WEIGHT CHECKPOINT_NAME DISABLE_TTA EVALUATE SAVE_PNG SAVE_PROBABILITY
  TOPN_ENABLED TOPN_SIZE TOPN_DICE_THRESHOLD TOPN_DEVICE TOPN_GPU TOPN_WORKERS TOPN_DISABLE_TTA
  ALLOW_FORMAL_TRAIN RUN_PURPOSE QUEUE_SYNC QUEUE_TEST CONTINUE_ON_ERROR QUEUE_RECEIPT_DIR
  RUN_DIR nnUNet_results JOB_LOG_FILE JOB_PID_FILE JOB_EXIT_FILE JOB_LAUNCH_FILE SELECTED_CHECKPOINT TEST_OUTPUT)
print_launch_settings() {
  local name
  printf '[LAUNCH SETTINGS] time=%s pid=%s\n' "$(date -Is)" "$$"
  for name in "${LAUNCH_KEYS[@]}"; do
    if [[ "$DATASET_KIND" != synapse && "$name" == TOPN_* && "$name" != TOPN_ENABLED ]]; then continue; fi
    printf '[PARAM] %-26s = %q\n' "$name" "${!name-}"
  done
}
print_launch_settings
if [[ ! -v CONDA_BASE ]]; then
  CONDA_BASE="/home/mlf/anaconda3"
  if [[ ! -f "$CONDA_BASE/etc/profile.d/conda.sh" ]]; then
    if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
      CONDA_BASE="$("$CONDA_EXE" info --base)"
    elif command -v conda >/dev/null 2>&1; then
      CONDA_BASE="$(conda info --base)"
    fi
  fi
fi
CONDA_BASE="${CONDA_BASE-/home/mlf/anaconda3}"
# CONDA_ENV_PREFIX 支持绝对环境路径或 Conda 环境名。两变量显式置空表示不自动激活（用于已经配置好的非 Conda 环境）。
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-${CONDA_BASE:+$CONDA_BASE/envs/nnunet}}"
export CONDA_BASE CONDA_ENV_PREFIX
if [[ -n "$CONDA_BASE" || -n "$CONDA_ENV_PREFIX" ]]; then
  [[ -n "$CONDA_BASE" && -n "$CONDA_ENV_PREFIX" && -f "$CONDA_BASE/etc/profile.d/conda.sh" ]] || { echo "无效 Conda 配置: $CONDA_BASE / $CONDA_ENV_PREFIX" >&2; exit 2; }
  set +u
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV_PREFIX"
  set -u
  echo "CONDA_BASE=$CONDA_BASE CONDA_ENV_PREFIX=$CONDA_ENV_PREFIX CONDA_PREFIX=${CONDA_PREFIX:-}"
else
  echo 'Conda 自动激活已显式关闭，使用当前 Python 环境'
fi
# 仅 Synapse 训练/恢复解析 TopN 参数；其他数据集不导入观察器配置。
if [[ "$DATASET_KIND" == synapse && "$ACTION" == train && "$MODE" != validate ]]; then
  "$PYTHON_BIN" -c 'from nnunetv2.training.topn_observer import config_from_env; print("TOPN_CONFIG", config_from_env())'
fi
# 通过带 __main__ 保护的入口执行原生 CLI，避免多进程 spawn 重复执行父进程入口。
# 精确打印实际执行的参数数组，不重新解析命令。
run_logged() {
  printf '[COMMAND]'; printf ' %q' "$@"; printf '\n'
  "$@"
}
run_cli() { run_logged "$PYTHON_BIN" -u research/native_cli.py "$@"; }
# 文件存在性检查失败必须有明确日志；成功读取由真正的 Python 加载位置记录。
require_nonempty_file() {
  local role="$1" path="$2"
  if [[ ! -s "$path" || ! -f "$path" ]]; then
    printf '[LOAD_FAILED] kind=%s stage=precheck source=%q reason=missing_or_empty_file\n' "$role" "$path" >&2
    return 2
  fi
}
record_launch() {
  local local_file="$1"; shift
  local name
  local -a values=()
  for name in "${LAUNCH_KEYS[@]}"; do
    if [[ "$DATASET_KIND" != synapse && "$name" == TOPN_* && "$name" != TOPN_ENABLED ]]; then continue; fi
    values+=("$name=${!name-}")
  done
  "$PYTHON_BIN" research/launch_metadata.py "$JOB_LAUNCH_FILE" "$local_file" "${values[@]}" -- "$@"
}
# 验证实际导入的是本工作树，避免使用 pip 安装的另一个版本。
"$PYTHON_BIN" -c 'import nnunetv2, pathlib; assert pathlib.Path(nnunetv2.__file__).resolve().parent == pathlib.Path.cwd()/"nnunetv2", nnunetv2.__file__'
# 独立的纯标准库预检：确保固定划分覆盖原生训练案例、测试病例不参与训练；不代表实际文件内容或患者级审计已通过。
preflight() { "$PYTHON_BIN" research/preflight.py "$NATIVE_DATASET" "$DATASET_KIND" "$1"; }
# 生成真实的 patch/batch 目录层级，来自已经生成的官方 Plans，而非虚构 224 或 16。
reserve_run() { "$PYTHON_BIN" research/preflight.py "$NATIVE_DATASET" "$DATASET_KIND" reserve; }
# 打印实际路径、配置、设备与模式，便于排查环境。
printf 'PROJECT_DIR=%s\nDATA_ROOT=%s\nnnUNet_raw=%s\nnnUNet_preprocessed=%s\nPRETRAINED_DIR=%s\nNATIVE_DATASET=%s\nCONFIG=%s\nTRAINER=%s\nFOLD=%s\nMODE=%s\nGPU=%s\n' "$PROJECT_DIR" "$DATA_ROOT" "$nnUNet_raw" "$nnUNet_preprocessed" "$PRETRAINED_DIR" "$NATIVE_DATASET" "$CONFIG" "$TRAINER" "$FOLD" "$MODE" "$CUDA_VISIBLE_DEVICES" >&2
case "$ACTION" in
  prepare)
    # 若目标原生目录还不存在，ColonDB 直接读取 EMCAD 的固定划分；Synapse 必须有真实 NIfTI 病例 manifest。
    if [[ ! -d "$nnUNet_raw/$NATIVE_DATASET" ]]; then
      if [[ "$DATASET_KIND" == colondb ]]; then
        run_logged "$PYTHON_BIN" research/stage_native.py "$NATIVE_DATASET" colondb "$COLONDB_SOURCE"
      else
        require_nonempty_file synapse_manifest "$SYNAPSE_MANIFEST"
        run_logged "$PYTHON_BIN" research/stage_native.py "$NATIVE_DATASET" synapse "$SYNAPSE_MANIFEST"
      fi
    fi
    # Synapse 调用原生五折算法，ColonDB 检查已有划分；官方规划使用 imagesTr 全体（含内部验证）。
    preflight prepare
    ID="${NATIVE_DATASET:7:3}"
    plan_args=(nnunetv2.experiment_planning.plan_and_preprocess_entrypoints plan_and_preprocess_entry -d "$((10#$ID))" -c "$CONFIG" -np "$WORKERS" --verify_dataset_integrity)
    record_launch "" "$PYTHON_BIN" -u research/native_cli.py "${plan_args[@]}"
    run_cli "${plan_args[@]}"
    ;;
  train)
    preflight train
    args=()
    case "$MODE" in
      train)
        [[ "$ALLOW_FORMAL_TRAIN" == 1 ]] || { echo '未完成验收：请先核对数据及冒烟测试；正式训练须设置 ALLOW_FORMAL_TRAIN=1' >&2; exit 2; }
        if [[ -n "$PRETRAINED_WEIGHT" ]]; then
          [[ "$PRETRAINED_WEIGHT" == /* ]] || PRETRAINED_WEIGHT="$PRETRAINED_DIR/$PRETRAINED_WEIGHT"
          require_nonempty_file pretrained_weights "$PRETRAINED_WEIGHT"
          args+=(-pretrained_weights "$PRETRAINED_WEIGHT")
        fi
        export PRETRAINED_WEIGHT
        export JOB_LOG_FILE JOB_PID_FILE JOB_EXIT_FILE JOB_LAUNCH_FILE
        RUN_DIR="$(reserve_run)"
        ;;
      resume|validate)
        : "${RUN_DIR:?请设置原训练 RUN_DIR}"
        export RUN_DIR
        [[ -z "$PRETRAINED_WEIGHT" ]] || { echo 'resume/validate 不接受预训练权重' >&2; exit 2; }
        preflight verify
        if [[ -z "$SEED" ]]; then
          SEED="$("$PYTHON_BIN" -c 'import json,sys; s=json.load(open(sys.argv[1])).get("seed"); print("" if s is None else s)' "$RUN_DIR/config.json")"
          export SEED
          if [[ -n "$SEED" ]]; then export PYTHONHASHSEED="$SEED"; fi
        fi
        test -d "$RUN_DIR/$NATIVE_DATASET/${TRAINER}__${PLANS}__${CONFIG}/fold_$FOLD"
        if [[ "$MODE" == resume ]]; then
          [[ "$ALLOW_FORMAL_TRAIN" == 1 ]] || exit 2
          args+=(--c)
        else
          args+=(--val --val_best)
        fi
        ;;
      *) echo 'MODE 必须为 train/resume/validate' >&2; exit 2;;
    esac
    # 禁止两个训练/恢复/内部验证任务同时写同一个实验目录；测试只读另行执行。
    exec 8>"$RUN_DIR/.research_train.lock"
    flock -n 8 || { echo 'RUN_DIR 正被另一训练任务使用' >&2; exit 2; }
    export nnUNet_results="$RUN_DIR"
    # 监督进程已经把 stdout/stderr 重定向到项目 logs/，不重复创建一份训练日志。
    if [[ "$QUEUE_SYNC" == 1 ]]; then printf '%s\n' "$RUN_DIR" > "$QUEUE_RECEIPT_DIR/run_dir.path"; fi
    echo "RUN_DIR=$RUN_DIR LOG_FILE=$JOB_LOG_FILE SEED=${SEED:-unset}"
    # 每次 train/resume/validate 独立记录，避免覆盖初次配置或前次记录。
    JOB_RECORD_DIR="$RUN_DIR/launch_records/$(basename "${JOB_LOG_FILE%.log}")"
    mkdir -p "$JOB_RECORD_DIR"
    train_args=(nnunetv2.run.run_training run_training_entry "$NATIVE_DATASET" "$CONFIG" "$FOLD" -tr "$TRAINER" -p "$PLANS" "${args[@]}")
    printf '[TRAINING CONFIG] %s\n' "$RUN_DIR/config.json"
    cat "$RUN_DIR/config.json"
    printf '\n'
    record_launch "$JOB_RECORD_DIR/launch.json" "$PYTHON_BIN" -u research/native_cli.py "${train_args[@]}"
    run_cli "${train_args[@]}"
    ;;
  test)
    preflight train
    # 测试必须显式指定训练目录，不扫描测试表现最好的权重；输出独立，原权重不覆盖。
    : "${RUN_DIR:?请设置原训练 RUN_DIR}"
    export RUN_DIR
    preflight verify
    model="$RUN_DIR/$NATIVE_DATASET/${TRAINER}__${PLANS}__${CONFIG}"
    # 默认使用原生独立验证选出的权重。若明确指定 topn/epoch_*.pth，只作轨迹复查，不得按测试指标选择正式结果。
    if [[ "$DATASET_KIND" == synapse && "$CHECKPOINT_NAME" =~ ^topn/epoch_[0-9]+_dice_([0-9]+\.[0-9]{4}|NA)_hd95_([0-9]+\.[0-9]{4}|NA)\.pth$ ]]; then
      echo '[OBSERVATION ONLY] 显式复查 TopN 候选，不是独立测试模型选择'
    else
      [[ "$CHECKPOINT_NAME" == checkpoint_best.safetensors || "$CHECKPOINT_NAME" == checkpoint_final.safetensors || "$CHECKPOINT_NAME" == checkpoint_best.pth || "$CHECKPOINT_NAME" == checkpoint_final.pth ]] || exit 2
    fi
    require_nonempty_file inference_checkpoint "$model/fold_$FOLD/$CHECKPOINT_NAME"
    require_nonempty_file inference_plans "$model/plans.json"
    require_nonempty_file inference_dataset_json "$model/dataset.json"
    if [[ ! -d "$nnUNet_raw/$NATIVE_DATASET/imagesTs" ]]; then
      printf '[LOAD_FAILED] kind=inference_input stage=precheck source=%q reason=missing_directory\n' "$nnUNet_raw/$NATIVE_DATASET/imagesTs" >&2
      exit 2
    fi
    mkdir -p "$RUN_DIR/test_results"
    out="$(mktemp -d "$RUN_DIR/test_results/predict_XXXXXXXX")"
    args=()
    [[ "$DISABLE_TTA" =~ ^[01]$ && "$SAVE_PROBABILITY" =~ ^[01]$ ]] || exit 2
    if [[ "$DISABLE_TTA" == 1 ]]; then args+=(--disable_tta); fi
    if [[ "$SAVE_PROBABILITY" == 1 ]]; then args+=(--save_probabilities); fi
    if [[ "$QUEUE_SYNC" == 1 ]]; then printf '%s\n' "$out" > "$QUEUE_RECEIPT_DIR/test_output.path"; fi
    SELECTED_CHECKPOINT="$model/fold_$FOLD/$CHECKPOINT_NAME"
    TEST_OUTPUT="$out"
    JOB_RECORD_DIR="$out"
    echo "CHECKPOINT=$SELECTED_CHECKPOINT OUTPUT=$out"
    [[ "$EVALUATE" =~ ^[01]$ && "$SAVE_PNG" =~ ^[01]$ ]] || exit 2
    predict_args=(nnunetv2.inference.predict_from_raw_data predict_entry_point_modelfolder -i "$nnUNet_raw/$NATIVE_DATASET/imagesTs" -o "$out/predictions" -m "$model" -f "$FOLD" -chk "$CHECKPOINT_NAME" -npp "$WORKERS" -nps "$WORKERS" "${args[@]}")
    evaluation_command=()
    evaluation_record=()
    if [[ "$EVALUATE" == 1 ]]; then
      eval_args=()
      if [[ "$SAVE_PNG" == 1 ]]; then eval_args+=(--save-png); fi
      evaluation_command=("$PYTHON_BIN" research/evaluate_native.py "$nnUNet_raw/$NATIVE_DATASET" "$out/predictions" "$out/evaluation" "$DATASET_KIND" "${eval_args[@]}")
      evaluation_record=(--research-evaluation-command "${evaluation_command[@]}")
    fi
    record_launch "$out/launch.json" "$PYTHON_BIN" -u research/native_cli.py "${predict_args[@]}" "${evaluation_record[@]}"
    run_cli "${predict_args[@]}" 2>&1 | tee "$out/test.log"
    if [[ "$EVALUATE" == 1 ]]; then
      run_logged "${evaluation_command[@]}" 2>&1 | tee "$out/evaluation.log"
    fi
    ;;
  *) exit 2;;
esac
