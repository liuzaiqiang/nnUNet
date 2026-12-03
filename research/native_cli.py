"""执行原生注册入口，保留 multiprocessing spawn 的主模块保护。"""
import importlib
import os
import sys

def main():
    module, function = sys.argv[1:3]
    sys.argv = [function, *sys.argv[3:]]
    if module == "nnunetv2.run.run_training" and function == "run_training_entry":
        value = os.environ.get("SEED", "")
        if value:
            from nnunetv2.utilities.research_seed import apply_seed, parse_seed
            apply_seed(parse_seed(value))
    getattr(importlib.import_module(module), function)()

if __name__ == "__main__":
    main()
