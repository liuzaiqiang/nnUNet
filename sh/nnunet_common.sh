#!/usr/bin/env bash
# 本脚本由六个公开入口 source，保持 nnU-Net 原生 CLI；不修改网络、损失或训练策略。
set -euo pipefail
# PROJECT_DIR 根据脚本位置解析，因此从其他目录启动也不会错读相对路径。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
# SHARED_ROOT 与 EMCAD 的 PROJECT_DIR/../../../../ 完全同一层级；允许显式覆盖各根目录。
SHARED_ROOT="$(cd "$PROJECT_DIR/../../../.." && pwd)"
# DATA_ROOT 指向公共原始数据的父目录，转换后的原生格式放独立子目录，不覆盖 EMCAD 数据。
DATA_ROOT="${DATA_ROOT:-$SHARED_ROOT/data}"
# PRETRAINED_DIR 仅作为可选预训练权重的查找根目录；原生 nnU-Net 默认从头训练。
PRETRAINED_DIR="${PRETRAINED_DIR:-$SHARED_ROOT/pretrained_pth}"
# nnUNet_raw 是原生 dataset.json/imagesTr/labelsTr/imagesTs 数据目录，不是 NPZ/H5 目录。
export nnUNet_raw="${nnUNet_raw:-$DATA_ROOT/nnUNet_raw}"
# nnUNet_preprocessed 是官方 fingerprint、plans、采样位置和预处理缓存目录，所有运行共享同一版本。
export nnUNet_preprocessed="${nnUNet_preprocessed:-$DATA_ROOT/nnUNet_preprocessed}"
# OUTPUT_ROOT 是本项目独立训练结果根，和原始数据完全分离。
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/model_pth}"
# PYTHON_BIN 必须是安装了本分支的独立环境；此处不自动修改 EMCAD 的 Conda。
PYTHON_BIN="${PYTHON_BIN:-python}"
# GPU 选择由调用者指定；物理 GPU 经过 CUDA_VISIBLE_DEVICES 映射为逻辑设备。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 关闭用户 site-packages 避免旧 nnU-Net 抢占本分支的模块。
export PYTHONNOUSERSITE=1
# 2d 为本次拟采用的单模型配置；官方允许其他配置，但不同配置不得直接混为相同实验。
CONFIG="${CONFIG:-2d}"
# 默认 Trainer 使用原作者 1000 epoch、SGD、PolyLR、深监督；不以 EMCAD 的 AdamW/224 强制替换。
TRAINER=nnUNetTrainer
# 官方 plans 标识与预处理缓存关联；本轮不允许替换为其他 planner 的 plans。
PLANS=nnUNetPlans
# 固定 fold 0 读取人工指定的 splits_final.json；不允许 all 或越界回落随机切分。
FOLD=0
# 预处理进程数只影响资源使用，不直接改变网络结构；较小默认值保护 CPU 内存。
WORKERS="${WORKERS:-2}"
# 默认不加载预训练权重。相对路径仅在明确指定时从共享预训练根目录解析。
PRETRAINED_WEIGHT="${PRETRAINED_WEIGHT:-}"
# 原生 best 为验证集 EMA pseudo Dice 选择；最终测试必须预先固定权重而非挑选测试指标。
CHECKPOINT_NAME="${CHECKPOINT_NAME:-checkpoint_best.safetensors}"
# 默认保留原作者 mirroring TTA；可在实验前显式设置 DISABLE_TTA=1，不能事后按测试指标挑选。
DISABLE_TTA="${DISABLE_TTA:-0}"
# 指标默认在测试预测完成后独立计算；0 只做原生预测，不计算指标。禁止根据测试指标切换模型或重新选择权重。
EVALUATE="${EVALUATE:-1}"
# SAVE_PNG=1 将为所有测试病例逐切片绘制论文叠加图及 FP/FN，可能明显增加磁盘和耗时。默认只生成真实无损预测和 CSV/JSON。
SAVE_PNG="${SAVE_PNG:-0}"
# 概率文件较大，默认关闭；开启时仍保存原始预测标签图。
SAVE_PROBABILITY="${SAVE_PROBABILITY:-0}"
# MODE=validate 或 resume 复用原先的 RUN_DIR；新建训练默认 train。
MODE="${MODE:-train}"
# 防止尚未验收的入口误启动长训练，正式运行需显式确认；不代表已通过冒烟测试。
ALLOW_FORMAL_TRAIN="${ALLOW_FORMAL_TRAIN:-0}"
# 每个数据集须提供明确的原生名称，如 Dataset801_Synapse；禁止猜测或复用错误的数据集编号。
: "${NATIVE_DATASET:?请设置 NATIVE_DATASET=DatasetXXX_Name}"
[[ "$NATIVE_DATASET" =~ ^Dataset[0-9]{3}_[A-Za-z0-9_-]+$ ]] || { echo 'invalid NATIVE_DATASET' >&2; exit 2; }
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "$CONFIG" == 2d ]] || { echo '本轮入口仅允许 2d；其他配置需要独立审计' >&2; exit 2; }
# 不调用 PATH 上可能属于其他环境的 nnUNetv2_*，而是直接调用本分支注册的 Python 函数。
run_cli() { "$PYTHON_BIN" -u -c "from $1 import $2; $2()" "${@:3}"; }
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
        COLONDB_SOURCE="${COLONDB_SOURCE:-$DATA_ROOT/polyp/target/ColonDB}"
        "$PYTHON_BIN" research/stage_native.py "$NATIVE_DATASET" colondb "$COLONDB_SOURCE"
      else
        : "${SYNAPSE_MANIFEST:?需要独立病例划分和真实 NIfTI 的 manifest JSON；拒绝从 test_vol 选权重}"
        "$PYTHON_BIN" research/stage_native.py "$NATIVE_DATASET" synapse "$SYNAPSE_MANIFEST"
      fi
    fi
    # 必须在预处理前建立人工划分并通过校验；官方规划仍使用 imagesTr 全体（含验证），需在论文声明。
    preflight prepare
    ID="${NATIVE_DATASET:7:3}"
    run_cli nnunetv2.experiment_planning.plan_and_preprocess_entrypoints plan_and_preprocess_entry -d "$((10#$ID))" -c "$CONFIG" -np "$WORKERS" --verify_dataset_integrity
    ;;
  train)
    preflight train
    args=()
    case "$MODE" in
      train)
        [[ "$ALLOW_FORMAL_TRAIN" == 1 ]] || { echo '未完成验收：请先核对数据及冒烟测试；正式训练须设置 ALLOW_FORMAL_TRAIN=1' >&2; exit 2; }
        if [[ -n "$PRETRAINED_WEIGHT" ]]; then
          [[ "$PRETRAINED_WEIGHT" == /* ]] || PRETRAINED_WEIGHT="$PRETRAINED_DIR/$PRETRAINED_WEIGHT"
          test -s "$PRETRAINED_WEIGHT"
          args+=(-pretrained_weights "$PRETRAINED_WEIGHT")
        fi
        export PRETRAINED_WEIGHT
        RUN_DIR="$(reserve_run)"
        ;;
      resume|validate)
        : "${RUN_DIR:?请设置原训练 RUN_DIR}"
        test -d "$RUN_DIR/$NATIVE_DATASET/${TRAINER}__${PLANS}__${CONFIG}/fold_$FOLD"
        if [[ "$MODE" == resume ]]; then
          [[ "$ALLOW_FORMAL_TRAIN" == 1 ]] || exit 2
          args+=(--c)
        else
          args+=(--val --val_best)
        fi
        [[ -z "$PRETRAINED_WEIGHT" ]] || { echo 'resume/validate 不接受预训练权重' >&2; exit 2; }
        ;;
      *) echo 'MODE 必须为 train/resume/validate' >&2; exit 2;;
    esac
    export nnUNet_results="$RUN_DIR"
    mkdir -p "$PROJECT_DIR/logs"
    log="$(mktemp "$PROJECT_DIR/logs/${NATIVE_DATASET}_${MODE}_XXXXXXXX.log")"
    echo "RUN_DIR=$RUN_DIR LOG_FILE=$log"
    run_cli nnunetv2.run.run_training run_training_entry "$NATIVE_DATASET" "$CONFIG" "$FOLD" -tr "$TRAINER" -p "$PLANS" "${args[@]}" 2>&1 | tee "$log"
    ;;
  test)
    preflight train
    # 测试必须显式指定训练目录，不扫描测试表现最好的权重；输出独立，原权重不覆盖。
    : "${RUN_DIR:?请设置原训练 RUN_DIR}"
    model="$RUN_DIR/$NATIVE_DATASET/${TRAINER}__${PLANS}__${CONFIG}"
    [[ "$CHECKPOINT_NAME" == checkpoint_best.safetensors || "$CHECKPOINT_NAME" == checkpoint_final.safetensors || "$CHECKPOINT_NAME" == checkpoint_best.pth || "$CHECKPOINT_NAME" == checkpoint_final.pth ]] || exit 2
    test -s "$model/fold_$FOLD/$CHECKPOINT_NAME"
    test -s "$model/plans.json"
    test -s "$model/dataset.json"
    test -d "$nnUNet_raw/$NATIVE_DATASET/imagesTs"
    mkdir -p "$RUN_DIR/test_results"
    out="$(mktemp -d "$RUN_DIR/test_results/predict_XXXXXXXX")"
    args=()
    [[ "$DISABLE_TTA" =~ ^[01]$ && "$SAVE_PROBABILITY" =~ ^[01]$ ]] || exit 2
    if [[ "$DISABLE_TTA" == 1 ]]; then args+=(--disable_tta); fi
    if [[ "$SAVE_PROBABILITY" == 1 ]]; then args+=(--save_probabilities); fi
    echo "CHECKPOINT=$model/fold_$FOLD/$CHECKPOINT_NAME OUTPUT=$out"
    run_cli nnunetv2.inference.predict_from_raw_data predict_entry_point_modelfolder -i "$nnUNet_raw/$NATIVE_DATASET/imagesTs" -o "$out/predictions" -m "$model" -f "$FOLD" -chk "$CHECKPOINT_NAME" -npp "$WORKERS" -nps "$WORKERS" "${args[@]}" 2>&1 | tee "$out/test.log"
    # 独立评价读取预先固定的原生测试标签，不修改原生预测，也不参与训练或权重选择。
    [[ "$EVALUATE" =~ ^[01]$ && "$SAVE_PNG" =~ ^[01]$ ]] || exit 2
    if [[ "$EVALUATE" == 1 ]]; then
      eval_args=()
      if [[ "$SAVE_PNG" == 1 ]]; then eval_args+=(--save-png); fi
      "$PYTHON_BIN" research/evaluate_native.py "$nnUNet_raw/$NATIVE_DATASET" "$out/predictions" "$out/evaluation" "$DATASET_KIND" "${eval_args[@]}" 2>&1 | tee "$out/evaluation.log"
    fi
    ;;
  *) exit 2;;
esac
