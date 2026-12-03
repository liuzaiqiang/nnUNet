#    Copyright 2020 Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
from pathlib import Path

# 默认以源码项目根目录为基准，而不是调用命令时的任意 cwd。共享原始/预处理数据只在明确执行准备流程时生成。
PROJECT_DIR = Path(__file__).resolve().parent.parent
SHARED_ROOT = (PROJECT_DIR / '../../../../').resolve()
DEFAULT_DATA_ROOT = SHARED_ROOT / 'data'
DEFAULT_PRETRAINED_ROOT = SHARED_ROOT / 'pretrained_pth'


def resolve_pretrained_weight(value):
    """相对预训练权重以共享目录为基准；绝对路径保持显式指定语义。

    本函数仅用于新训练的可选预训练输入，不参与恢复或测试 checkpoint 定位。
    默认从头训练时不会调用，也不会自动搜索任何权重。文件是否存在及格式
    兼容性由调用入口和原生 checkpoint 读取器校验。
    """
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    root = Path(os.environ.get('PRETRAINED_DIR', str(DEFAULT_PRETRAINED_ROOT))).expanduser()
    return str((root / path).resolve())

"""
PLEASE READ documentation/setting_up_paths.md FOR INFORMATION TO HOW TO SET THIS UP
"""


class _EnvPath(os.PathLike):
    def __init__(self, env_var_name: str, missing_message: str, default=None):
        self.env_var_name = env_var_name
        self.missing_message = missing_message
        self.default = default

    def get(self):
        return os.environ.get(self.env_var_name, self.default)

    def is_set(self) -> bool:
        return self.get() is not None

    def require(self) -> str:
        value = self.get()
        if value is None:
            raise RuntimeError(
                f"{self.env_var_name} is not defined. {self.missing_message} "
                f"Please read documentation/setting_up_paths.md for information on how to set this up."
            )
        return value

    def __fspath__(self) -> str:
        return self.require()

    def __str__(self) -> str:
        return self.require()

    def __repr__(self) -> str:
        value = self.get()
        return repr(value) if value is not None else f"<unset {self.env_var_name}>"

    def __bool__(self) -> bool:
        return self.is_set()

    def __eq__(self, other) -> bool:
        if other is None:
            return self.get() is None
        if isinstance(other, _EnvPath):
            return self.get() == other.get()
        return self.get() == other


nnUNet_raw = _EnvPath(
    'nnUNet_raw',
    "nnU-Net can only be used on data for which preprocessed files are already present on your system. "
    "nnU-Net cannot be used for experiment planning and preprocessing like this. If this is not intended, ",
    default=str(DEFAULT_DATA_ROOT / 'nnUNet_raw'),
)
nnUNet_preprocessed = _EnvPath(
    'nnUNet_preprocessed',
    "nnU-Net cannot be used for preprocessing or training. If this is not intended, ",
    default=str(DEFAULT_DATA_ROOT / 'nnUNet_preprocessed'),
)
nnUNet_results = _EnvPath(
    'nnUNet_results',
    "nnU-Net cannot be used for training or inference. If this is not intended behavior, ",
    default=str(PROJECT_DIR / 'model_pth'),
)
nnUNet_extTrainer = _EnvPath(
    'nnUNet_extTrainer',
    "nnU-Net cannot locate custom trainer classes from external directories. If this is not intended, "
)
