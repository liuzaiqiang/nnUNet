"""执行原生注册入口，保留 multiprocessing spawn 的主模块保护。"""
import importlib
import sys

def main():
    module, function = sys.argv[1:3]
    sys.argv = [function, *sys.argv[3:]]
    getattr(importlib.import_module(module), function)()

if __name__ == "__main__":
    main()
