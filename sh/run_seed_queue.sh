#!/usr/bin/env bash
# 参考 EMCAD run_seed_queue.sh：按 SEED 串行复用现有启动器；不另写网络、数据、优化器或测试算法。
set -euo pipefail
set +m
# 从脚本位置确定项目路径，不依赖用户当前目录。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
# 0 默认遇到失败即停；1 记录失败并继续。即使继续运行，任一失败最终仍返回非零。
export CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
# 与 EMCAD 参考队列一致默认只训练；设 1 则每个 seed 完成训练后自动复用单次测试入口。
export QUEUE_TEST="${QUEUE_TEST:-0}"
# 必须明确授权长训练；队列不能绕过单次训练入口的保护。
[[ "${ALLOW_FORMAL_TRAIN:-0}" == 1 ]] || { echo '请先完成环境/数据验收，再设置 ALLOW_FORMAL_TRAIN=1' >&2; exit 2; }
[[ "$CONTINUE_ON_ERROR" =~ ^[01]$ && "$QUEUE_TEST" =~ ^[01]$ ]] || exit 2
# 固定同一模型、同一 fold、相同超参数和数据；按参数顺序使用种子，允许重复。队列从头训练，不接收恢复 RUN_DIR。
[[ "${MODE:-train}" == train && -z "${RUN_DIR:-}" ]] || { echo '队列只接受新训练，不接受 MODE=resume/validate 或 RUN_DIR' >&2; exit 2; }
# 测试只能用预先约定的原生 best/final，不根据 TopN 的外部指标选权重。
export CHECKPOINT_NAME="${CHECKPOINT_NAME:-checkpoint_best.safetensors}"
if [[ "$QUEUE_TEST" == 1 ]]; then
  [[ "$CHECKPOINT_NAME" == checkpoint_best.safetensors || "$CHECKPOINT_NAME" == checkpoint_final.safetensors ]] || { echo '队列测试只能预先固定 native best/final safetensors' >&2; exit 2; }
  export EVALUATE=1
fi
WORKER=0
if [[ "${1:-}" == --queue-worker ]]; then
  [[ $# -ge 4 && -d "$2" ]] || exit 2
  WORKER=1
  QUEUE_DIR="$2"
  shift 2
fi
if (( $# < 2 )); then
  echo '用法: ALLOW_FORMAL_TRAIN=1 bash sh/run_seed_queue.sh <synapse|colondb> <seed1> [seed2 ...]' >&2
  exit 2
fi
DATASET_KEY="${1,,}"
shift
case "$DATASET_KEY" in
  synapse) export NATIVE_DATASET="${NATIVE_DATASET:-Dataset801_Synapse}" ;;
  colondb) export NATIVE_DATASET="${NATIVE_DATASET:-Dataset802_ColonDB}" ;;
  *) echo '仅支持当前已有入口 synapse / colondb，不扩展其他数据集' >&2; exit 2 ;;
esac
export FOLD="${FOLD:-0}"
if [[ "$DATASET_KEY" == synapse ]]; then
  [[ "$FOLD" =~ ^[0-4]$ ]] || exit 2
else
  [[ "$FOLD" == 0 ]] || exit 2
fi
# 完整验证所有种子格式后才启动第一轮。同一 seed 可出现任意多次，每个位置均为新实验，不去重。
for seed in "$@"; do
  [[ "$seed" =~ ^(0|[1-9][0-9]{0,9})$ ]] && (( seed <= 4294967295 )) || { echo "非法 seed: $seed" >&2; exit 2; }
done
# 队列互斥按本机、当前项目及训练 GPU 的首个可见设备标识；不同 GPU 可分别排队。
# 这是本项目队列的防重复提交保护，不是全机 GPU 调度器，不覆盖独立手动训练。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
QUEUE_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
[[ "$QUEUE_GPU" =~ ^([0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)$ ]] || { echo 'invalid queue GPU identifier' >&2; exit 2; }
# 将 GPU/MIG 标识中的斜杠编码为下划线，避免形成意外路径层级。
QUEUE_GPU_KEY="${QUEUE_GPU//\//_}"
QUEUE_HOST="$(hostname)"
[[ "$QUEUE_HOST" =~ ^[A-Za-z0-9._-]+$ ]] || exit 2
command -v setsid >/dev/null
command -v flock >/dev/null
command -v ps >/dev/null
command -v awk >/dev/null
if [[ "$WORKER" == 0 ]]; then
  # 外层队列本身后台运行；每个单次入口在队列内部使用同一 worker 的同步执行模式，避免对已脱离父进程的 PID 使用 wait。
  mkdir -p "$PROJECT_DIR/logs"
  QUEUE_DIR="$(mktemp -d "$PROJECT_DIR/logs/seed_queue_${DATASET_KEY}_fold${FOLD}_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
  # 父进程先忽略 HUP，子进程继承忽略状态，消除 fork 到 nohup 生效前的短暂挂断窗口。
  trap '' HUP
  nohup bash "$SCRIPT_DIR/run_seed_queue.sh" --queue-worker "$QUEUE_DIR" "$DATASET_KEY" "$@" </dev/null >"$QUEUE_DIR/queue.log" 2>&1 &
  QUEUE_PID=$!
  printf '%s\n' "$QUEUE_PID" > "$QUEUE_DIR/queue.pid"
  printf '[SUBMITTED] PID=%s\nQUEUE_DIR=%s\nLOG_FILE=%s/queue.log\nEXIT_FILE=%s/queue.exitcode\n' "$QUEUE_PID" "$QUEUE_DIR" "$QUEUE_DIR" "$QUEUE_DIR"
  printf '查看日志: tail -f %q\n' "$QUEUE_DIR/queue.log"
  exit 0
fi
ACTIVE_PID=""
finish_queue() {
  local rc="$1"
  printf '[QUEUE END] %s exit_code=%s\n' "$(date -Is)" "$rc"
  printf '%s\n' "$rc" > "$QUEUE_DIR/queue.exitcode.tmp"
  mv -f "$QUEUE_DIR/queue.exitcode.tmp" "$QUEUE_DIR/queue.exitcode"
}
stop_queue() {
  local rc="$1"
  echo "[QUEUE] interrupted; no further seeds; active_pid=${ACTIVE_PID:-none}"
  if [[ -n "$ACTIVE_PID" ]]; then
    # 每个阶段由 setsid 创建独立进程组；终止该组而非单独杀掉监督 Bash，避免其训练/评价子进程继续占用 GPU。
    kill -TERM -- "-$ACTIVE_PID" 2>/dev/null || kill -TERM "$ACTIVE_PID" 2>/dev/null || true
    wait "$ACTIVE_PID" 2>/dev/null || true
  fi
  exit "$rc"
}
trap 'finish_queue "$?"' EXIT
trap 'stop_queue 130' INT
trap 'stop_queue 143' TERM
# 整条队列持锁，包含训练与可选测试；锁文件不能在运行时删除，FD 关闭后内核自动释放。
mkdir -p "$PROJECT_DIR/logs/.queue_locks"
exec 9>>"$PROJECT_DIR/logs/.queue_locks/${QUEUE_HOST}_gpu_${QUEUE_GPU_KEY}.lock"
if ! flock -n 9; then
  echo "[ERROR] 本项目本机 GPU=$QUEUE_GPU 已有运行中的种子队列；拒绝重复启动"
  exit 7
fi
printf '[QUEUE LOCK] host=%s gpu=%s\n' "$QUEUE_HOST" "$QUEUE_GPU"
printf '[QUEUE START] dataset=%s fold=%s seeds=%s test=%s purpose=%s\n' "$DATASET_KEY" "$FOLD" "$*" "$QUEUE_TEST" "${RUN_PURPOSE:-}"
printf 'seed\ttrain_status\ttest_status\trun_dir\ttrain_log\ttest_log\ttest_output\trun_index\trun_timestamp\n' > "$QUEUE_DIR/results.tsv"
# 记录不可变的种子顺序；单次 config.json 仍是训练超参数和划分的权威记录。
printf '%s\n' "$@" > "$QUEUE_DIR/seeds.txt"
read_receipt() {
  if [[ -f "$1" ]]; then cat "$1"; fi
}
run_stage() {
  local stage="$1" receipt="$2"; shift 2
  local rc=0 marker stage_pid remaining attempt
  mkdir "$receipt" || return 3
  # exec worker preserves child identity; setsid isolates each training/testing process group.
  setsid env NNUNET_QUEUE_SYNC=1 QUEUE_RECEIPT_DIR="$receipt" MODE=train "$@" \
    bash "$SCRIPT_DIR/start_${stage}_${DATASET_KEY}.sh" &
  ACTIVE_PID=$!
  printf '[STAGE] run_index=%s seed=%s stage=%s pid=%s receipt=%s\n' "$RUN_INDEX" "$SEED" "$stage" "$ACTIVE_PID" "$receipt"
  stage_pid="$ACTIVE_PID"
  if wait "$stage_pid"; then rc=0; else rc=$?; fi
  # wait 只能保证直接子进程退出；异常时其增强/推理子进程可能仍在同一进程组。
  # 给正常退出的辅助进程最多约2秒收尾；僵尸进程不占GPU，不视为活跃任务。
  remaining=""
  for ((attempt=0; attempt<21; attempt++)); do
    if ! remaining="$(ps -eo pgid=,stat= | awk -v pg="$stage_pid" '$1==pg && $2 !~ /^Z/ {print $0}')"; then
      echo '[ERROR] 无法确认阶段进程组状态；停止整个队列' >&2
      exit 6
    fi
    [[ -n "$remaining" ]] || break
    if (( attempt < 20 )); then sleep 0.1; fi
  done
  if [[ -n "$remaining" ]]; then
    printf '[ERROR] 阶段退出后仍有活跃子进程，禁止启动下一 seed（即使 CONTINUE_ON_ERROR=1）:\n%s\n' "$remaining" >&2
    kill -TERM -- "-$stage_pid" 2>/dev/null || true
    exit 6
  fi
  ACTIVE_PID=""
  marker="$(read_receipt "$receipt/job.exit.path")"
  if [[ "$rc" == 0 ]]; then
    if [[ -z "$marker" || ! -f "$marker" || "$(cat "$marker")" != 0 ]]; then
      echo '[ERROR] worker success receipt missing or nonzero' >&2
      rc=3
    fi
  fi
  return "$rc"
}
FAILED=0
RUN_INDEX=0
for seed in "$@"; do
  RUN_INDEX=$((RUN_INDEX + 1))
  export SEED="$seed"
  # 每次实际开始时获取秒级时间戳，与 EMCAD 的命名风格一致；相同 seed 也分别创建目录。
  RUN_TIMESTAMP="$(date +%Y%m%d%H%M%S)"
  SEED_DIR="$QUEUE_DIR/seed_${SEED}_${RUN_TIMESTAMP}"
  # 仅在异常快速失败等导致同秒目录已存在时，等到下一个时间戳；正常训练无需等待。
  while [[ -e "$SEED_DIR" ]]; do
    sleep 1
    RUN_TIMESTAMP="$(date +%Y%m%d%H%M%S)"
    SEED_DIR="$QUEUE_DIR/seed_${SEED}_${RUN_TIMESTAMP}"
  done
  mkdir "$SEED_DIR"
  train_status=0
  test_status=SKIPPED
  run_dir=""
  test_output=""
  echo "[QUEUE] start run_index=$RUN_INDEX seed=$SEED timestamp=$RUN_TIMESTAMP $(date -Is)"
  if run_stage train "$SEED_DIR/train"; then
    run_dir="$(read_receipt "$SEED_DIR/train/run_dir.path")"
    # 原生 graceful exit 有可能返回0但只留下 latest；必须存在 final 才认定完整训练结束。
    final="$run_dir/$NATIVE_DATASET/nnUNetTrainer__nnUNetPlans__2d/fold_$FOLD/checkpoint_final.safetensors"
    if [[ -z "$run_dir" || ! -s "$run_dir/config.json" || ! -s "$final" ]]; then
      echo '[ERROR] complete training checkpoint missing' >&2
      train_status=4
    fi
  else
    train_status=$?
    run_dir="$(read_receipt "$SEED_DIR/train/run_dir.path")"
  fi
  if [[ "$train_status" == 0 && "$QUEUE_TEST" == 1 ]]; then
    if run_stage test "$SEED_DIR/test" "RUN_DIR=$run_dir"; then
      test_status=0
      test_output="$(read_receipt "$SEED_DIR/test/test_output.path")"
      if [[ -z "$test_output" || ! -s "$test_output/evaluation/summary.json" ]]; then
        echo '[ERROR] evaluation summary missing' >&2
        test_status=5
      fi
    else
      test_status=$?
      test_output="$(read_receipt "$SEED_DIR/test/test_output.path")"
    fi
  fi
  train_log="$(read_receipt "$SEED_DIR/train/job.log.path")"
  test_log="$(read_receipt "$SEED_DIR/test/job.log.path")"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$SEED" "$train_status" "$test_status" "$run_dir" "$train_log" "$test_log" "$test_output" "$RUN_INDEX" "$RUN_TIMESTAMP" >> "$QUEUE_DIR/results.tsv"
  echo "[QUEUE] run_index=$RUN_INDEX seed=$SEED train=$train_status test=$test_status run_dir=$run_dir"
  if [[ "$train_status" != 0 || ( "$test_status" != 0 && "$test_status" != SKIPPED ) ]]; then
    FAILED=1
    if [[ "$CONTINUE_ON_ERROR" == 0 ]]; then
      echo '[QUEUE] failed; stop before next seed'
      if [[ "$train_status" != 0 ]]; then exit "$train_status"; else exit "$test_status"; fi
    fi
  fi
done
exit "$FAILED"
