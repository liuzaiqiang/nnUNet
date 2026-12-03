#!/usr/bin/env bash
# 参考 EMCAD install_sld_emcad.sh 的 nohup、分阶段日志和 CUDA 实测设计；不修改 base 或其他模型的环境。
set -Eeuo pipefail
# 以安装脚本自身所在位置定位项目，无论从哪个终端目录启动，均安装当前 checkout 的源码。
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
PROJECT_DIR="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
cd "$PROJECT_DIR"
# 安装日志默认独立存放在项目 sh/logs，可通过 INSTALL_LOG_ROOT 指定其他磁盘目录。
LOG_ROOT="${INSTALL_LOG_ROOT:-$PROJECT_DIR/sh/logs}"
# Conda 环境名默认 nnunet，不强制使用 sld_ 前缀；不允许修改 base 或自动删除已存在的环境。
ENV_NAME="${ENV_NAME:-nnunet}"
[[ "$ENV_NAME" =~ ^[A-Za-z0-9_-]+$ && "$ENV_NAME" != base ]] || { echo '非法环境名' >&2; exit 2; }
# Python 3.11 是当前 v2.9.0 pyproject.toml 要求的最低主次版本，Conda 选择可用补丁版本。
PYTHON_VERSION=3.11
# 采用满足作者 torch>=2.1.2,!=2.9.* 约束的官方 CUDA 12.6 wheel；不是 EMCAD 的 CUDA 12.1 固定组合。
TORCH_VERSION=2.8.0+cu126
TORCHVISION_VERSION=0.23.0+cu126
# 可覆盖索引地址用于校园网络/镜像，但必须仍提供相同版本 CUDA wheel。
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
# 使用 PyPI 官方索引为默认；如需要国内镜像，启动前显式设置 PIP_INDEX_URL，不修改全局 pip 配置。
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# 指定已有 Conda base，空值时通过当前 conda 或 CONDA_EXE 自动发现，不硬编码服务器用户名。
if [[ ! -v CONDA_BASE ]]; then
  CONDA_BASE="/home/mlf/anaconda3"
  [[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]] || CONDA_BASE=""
fi
CONDA_BASE="${CONDA_BASE-}"
# 可显式指定自定义 Conda 环境的绝对路径或环境名；未指定时按 ENV_NAME 创建环境。
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX-}"
# 已存在环境默认拒绝操作，显式 REUSE_ENV=1 才允许在用户已有的同名环境内安装依赖；不会重建或删除。
REUSE_ENV="${REUSE_ENV:-0}"
[[ "$REUSE_ENV" =~ ^[01]$ ]] || exit 2
# 无卡安装模式可在用户明确设置 REQUIRE_CUDA=0 时使用，但不会被记为 GPU 验收通过。
REQUIRE_CUDA="${REQUIRE_CUDA:-1}"
[[ "$REQUIRE_CUDA" =~ ^[01]$ ]] || exit 2
export REQUIRE_CUDA
if [[ $# == 0 ]]; then
  mkdir -p "$LOG_ROOT"
  LOG_DIR="$(mktemp -d "$LOG_ROOT/install_${ENV_NAME}_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
  nohup bash "$SCRIPT_PATH" --foreground "$LOG_DIR" </dev/null >"$LOG_DIR/install.log" 2>&1 &
  PID=$!
  printf '%s\n' "$PID" > "$LOG_DIR/installer.pid"
  printf '[SUBMITTED] PID=%s\nLOG_DIR=%s\nLOG_FILE=%s/install.log\nEXIT_FILE=%s/exitcode\n' "$PID" "$LOG_DIR" "$LOG_DIR" "$LOG_DIR"
  printf '查看日志: tail -f %q\n' "$LOG_DIR/install.log"
  exit 0
fi
[[ $# == 2 && "$1" == --foreground && -d "$2" ]] || exit 2
LOG_DIR="$2"
trap 'rc=$?; printf "[END] %s exit_code=%s\n" "$(date -Is)" "$rc"; printf "%s\n" "$rc" > "$LOG_DIR/exitcode.tmp" && mv -f "$LOG_DIR/exitcode.tmp" "$LOG_DIR/exitcode"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# 逐阶段命令输出同时保存到独立阶段日志和总日志；pipefail 让 pip/conda 的真实错误退出码传递到监督进程。
step() {
  local name="$1"; shift
  printf '[STEP] %s %s\n' "$(date -Is)" "$name"
  "$@" 2>&1 | tee "$LOG_DIR/$name.log"
}
printf '[START] project=%s env=%s\n' "$PROJECT_DIR" "$ENV_NAME"
# 只锁住当前项目的同名安装任务，防止重复启动；其他 checkout 中同名 Conda 环境仍需用户避免并发操作。
mkdir -p "$PROJECT_DIR/sh/logs"
exec 9>"$PROJECT_DIR/sh/logs/install_${ENV_NAME}.lock"
flock -n 9 || { echo '同名安装正在执行' >&2; exit 2; }
if [[ -z "$CONDA_BASE" ]]; then
  if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
    CONDA_BASE="$("$CONDA_EXE" info --base)"
  elif command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
  else
    echo '找不到已有 Conda；请设置 CONDA_BASE=/实际路径' >&2; exit 2
  fi
fi
test -f "$CONDA_BASE/etc/profile.d/conda.sh"
# Conda 激活钩子可能访问未定义变量，临时关闭 nounset；完成后立即恢复严格模式。
set +u
source "$CONDA_BASE/etc/profile.d/conda.sh"
set -u
TARGET_ENV="${CONDA_ENV_PREFIX:-$ENV_NAME}"
# 禁止对 base 安装；绝对路径使用 -p，环境名使用 -n，均先检查是否已存在。
if [[ "$TARGET_ENV" == /* ]]; then
  TARGET_ENV="$(realpath -m "$TARGET_ENV")"
  [[ "$TARGET_ENV" != "$(realpath "$CONDA_BASE")" ]] || { echo '拒绝修改 base' >&2; exit 2; }
  CREATE_ARGS=(-p "$TARGET_ENV")
else
  [[ "$TARGET_ENV" =~ ^[A-Za-z0-9_-]+$ && "$TARGET_ENV" != base && "$TARGET_ENV" != root ]] || { echo '非法环境名' >&2; exit 2; }
  CREATE_ARGS=(-n "$TARGET_ENV")
fi
ENV_JSON="$(conda env list --json)"
if printf '%s' "$ENV_JSON" | "$CONDA_BASE/bin/python" -c 'import sys,json,pathlib; t=pathlib.Path(sys.argv[1]); sys.exit(0 if any((pathlib.Path(p).resolve()==t.resolve() if t.is_absolute() else pathlib.Path(p).name==t.name) for p in json.load(sys.stdin)["envs"]) else 1)' "$TARGET_ENV" || [[ "$TARGET_ENV" == /* && -e "$TARGET_ENV" ]]; then
  [[ "$REUSE_ENV" == 1 ]] || { echo "环境已存在：$TARGET_ENV；拒绝默认修改，核实后设置 REUSE_ENV=1" >&2; exit 2; }
else
  step 01_create_conda_env conda create -y "${CREATE_ARGS[@]}" "python=$PYTHON_VERSION" pip
fi
set +u
conda activate "$TARGET_ENV"
set -u
python -c 'import sys; assert sys.version_info[:2]==(3,11), sys.version'
# 先安装官方 CUDA wheel，再用 constraints 约束后续解析，避免普通 PyPI 重新替换 CUDA 版本。
step 02_pytorch_cuda python -m pip install --retries 5 --index-url "$TORCH_INDEX_URL" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION"
CONSTRAINTS="$LOG_DIR/constraints.txt"
printf 'torch==%s\ntorchvision==%s\n' "$TORCH_VERSION" "$TORCHVISION_VERSION" > "$CONSTRAINTS"
# 其余依赖按照该分支 pyproject.toml 自动解析；overlay 是本项目额外可视化功能所需。
step 03_project_dependencies python -m pip install --retries 5 -c "$CONSTRAINTS" -e . "segmentation-mask-overlay==0.3.4"
step 04_pip_check python -m pip check
# 先检查源码路径与关键依赖，再在每张可见 GPU 上实际运行卷积前向、反向和同步。
step 05_cuda_smoke python - <<'PY'
import os
import pathlib
import sys
import torch
import torchvision
import nnunetv2
import SimpleITK
import blosc2
import safetensors
import dynamic_network_architectures
import segmentation_mask_overlay
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
assert pathlib.Path(nnunetv2.__file__).resolve().parent == pathlib.Path.cwd() / "nnunetv2"
assert torch.__version__ == "2.8.0+cu126", torch.__version__
assert torchvision.__version__ == "0.23.0+cu126", torchvision.__version__
assert torch.version.cuda == "12.6", torch.version.cuda
print("Python", sys.version, "Torch", torch.__version__, "CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    if os.environ["REQUIRE_CUDA"] == "1":
        raise RuntimeError("CUDA unavailable: inspect driver and GPU visibility")
    print("GPU CHECK: NOT RUN (explicit CPU-only installation)")
else:
    for i in range(torch.cuda.device_count()):
        dev = torch.device("cuda", i)
        layer = torch.nn.Conv2d(3, 8, 3, padding=1).to(dev)
        x = torch.randn(2, 3, 32, 32, device=dev, requires_grad=True)
        layer(x).square().mean().backward()
        torch.cuda.synchronize(dev)
        assert torch.isfinite(x.grad).all()
        print("GPU CHECK: PASS", i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
PY
# 记录实际安装结果，而非把约束文件当成完整锁定；保留可追溯的环境版本与源码提交。
python -m pip freeze > "$LOG_DIR/pip-freeze.txt"
conda list --explicit > "$LOG_DIR/conda-explicit.txt"
git rev-parse HEAD > "$LOG_DIR/git-commit.txt"
printf '[COMPLETE] conda activate %s; GPU convolution check is not full nnU-Net model acceptance.\n' "$TARGET_ENV"
