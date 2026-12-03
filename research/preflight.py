"""科研入口的结构性预检，不导入 torch、不读取测试标签、不执行训练。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime
import tempfile
from nnunetv2.utilities.load_diagnostics import load_notice

LABELS = {
    "synapse": {"background": 0, "aorta": 1, "gallbladder": 2, "left kidney": 3,
                "right kidney": 4, "liver": 5, "pancreas": 6, "spleen": 7, "stomach": 8},
    "colondb": {"background": 0, "polyp": 1},
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read_json(path):
    with load_notice("configuration.json", path):
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)

def label_ids(folder, ending):
    require(folder.is_dir(), f"缺少目录: {folder}")
    files = sorted(folder.glob("*" + ending))
    require(all(p.is_file() and p.stat().st_size > 0 for p in files), f"空文件或损坏链接: {folder}")
    return {p.name[:-len(ending)] for p in files}

def image_ids(folder, ending):
    ids = label_ids(folder, ending)
    require(all(i.endswith("_0000") for i in ids), f"当前入口要求单文件 CT 或 RGB，每个 case 必须以 _0000 结尾: {folder}")
    return {i[:-5] for i in ids}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("kind", choices=LABELS)
    parser.add_argument("action", choices=["prepare", "train", "reserve", "verify"])
    args = parser.parse_args()
    raw = Path(os.environ["nnUNet_raw"]) / args.dataset
    prep = Path(os.environ["nnUNet_preprocessed"]) / args.dataset
    dataset = read_json(raw / "dataset.json")
    require(dataset["labels"] == LABELS[args.kind], f"类别映射不匹配: {dataset['labels']}")
    ending = dataset["file_ending"]
    require(ending == (".nii.gz" if args.kind == "synapse" else ".png"), "请使用真实空间 NIfTI 或无损 PNG 原生数据")
    channels = set(dataset["channel_names"])
    require(channels == ({"0"} if args.kind == "synapse" else {"0", "1", "2"}), "输入通道配置不符")
    train = image_ids(raw / "imagesTr", ending)
    labels = label_ids(raw / "labelsTr", ending)
    test = image_ids(raw / "imagesTs", ending)
    require(train and test and train == labels, "训练图像与标签必须一一对应，测试集必须非空")
    require(len(train) == dataset["numTraining"], "numTraining 与实际训练案例数量不同")
    require(not train & test, "训练/验证候选与测试 case ID 重叠")
    split_path = prep / "splits_final.json"
    fold = int(os.environ.get("FOLD", "0"))
    if args.kind == "synapse":
        require(len(train) == 18 and len(test) == 12, "Synapse 必须保留外部 18/12 病例划分")
        # 与原作者 do_split 完全相同的排序、seed 和 KFold 实现，不从外部 12 例选权重。
        from nnunetv2.utilities.crossval_split import generate_crossval_split
        expected = generate_crossval_split(sorted(train), seed=12345, n_splits=5)
        require(0 <= fold < 5, "Synapse fold 必须为 0..4")
        if not split_path.exists():
            require(args.action == "prepare", "先执行 prepare 生成原生五折")
            prep.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=prep, delete=False) as f:
                json.dump(expected, f, indent=2)
                temp = Path(f.name)
            try:
                # 原子发布且不覆盖其他任务已生成的文件。
                try:
                    os.link(temp, split_path)
                except FileExistsError:
                    pass
            finally:
                temp.unlink()
        require(read_json(split_path) == expected, "现有 splits_final.json 不是原生五折；请先备份旧划分并重新 prepare，禁止静默覆盖")
    else:
        require(fold == 0, "ColonDB 固定既有划分，只允许 fold 0")
    with load_notice("configuration.split", split_path):
        split_bytes = split_path.read_bytes()
        splits = json.loads(split_bytes)
    require(isinstance(splits, list) and len(splits) == (5 if args.kind == "synapse" else 1), "划分数量不符")
    split = splits[fold]
    tr, va = split["train"], split["val"]
    require(isinstance(tr, list) and isinstance(va, list), "split 必须为列表")
    require(all(isinstance(x, str) for x in tr + va), "case ID 必须为字符串")
    require(tr and va and len(set(tr)) == len(tr) and len(set(va)) == len(va), "空划分或重复 case")
    require(not set(tr) & set(va) and set(tr) | set(va) == train, "划分重叠或与 imagesTr 不完全一致")
    require(not (set(tr) | set(va)) & test, "测试集进入训练或验证")
    if args.action == "prepare":
        print(f"结构预检: train={len(tr)} val={len(va)} test={len(test)} split_sha256={hashlib.sha256(split_bytes).hexdigest()}")
        return
    plans_path = prep / "nnUNetPlans.json"
    plans = read_json(plans_path)
    config = plans["configurations"]["2d"]
    patch = config["patch_size"]
    batch = config["batch_size"]
    require(len(patch) == 2 and all(type(x) is int and x > 0 for x in patch), "2d patch 配置不合法")
    require(type(batch) is int and batch > 0, "batch_size 不合法")
    require((prep / config["data_identifier"]).is_dir(), "缺少 2d 预处理目录")
    if args.action == "train":
        print(f"原生 plans: patch={patch}, batch={batch}; 结构预检通过，尚未证明内容或 GPU 正确")
        return
    # 只使用本分支固定的原生默认 Trainer 的实质参数，避免把用户未生效的 shell 变量写进路径。
    from nnunetv2.utilities.research_seed import parse_seed
    raw_seed = os.environ.get("SEED", "")
    seed = parse_seed(raw_seed) if raw_seed else None
    root = Path(os.environ.get("OUTPUT_ROOT", "model_pth")).resolve()
    if args.action == "verify":
        run = Path(os.environ["RUN_DIR"]).resolve()
        meta = read_json(run / "config.json")
        expected_meta = {
            "dataset": args.dataset, "kind": args.kind, "configuration": "2d", "fold": fold,
            "patch_size": patch, "batch_size": batch,
            "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
            "plans_sha256": hashlib.sha256(plans_path.read_bytes()).hexdigest(),
            "dataset_json_sha256": hashlib.sha256((raw / "dataset.json").read_bytes()).hexdigest(),
            "train": tr, "val": va, "test": sorted(test),
        }
        require(all(meta.get(k) == v for k, v in expected_meta.items()), "RUN_DIR 的数据、fold 或 Plans 与当前实验不一致")
        if seed is not None:
            require(meta.get("seed") == seed, "RUN_DIR seed does not match requested SEED")
        print("RUN_DIR metadata verified:", run)
        return
    weight = os.environ.get("PRETRAINED_WEIGHT", "")
    weight_hash = None
    if weight:
        with open(weight, "rb") as stream:
            weight_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    run_base = (root / args.dataset / "trainer_nnUNetTrainer" / "config_2d"
                / ("patch_" + "x".join(map(str, patch))) / f"batch_{batch}"
                / "epochs_1000" / "optimizer_SGD" / "lr_0.01"
                / ("pretrain_" + (weight_hash[:12] if weight_hash else "none"))
                / f"fold_{fold}" / (f"seed_{seed}" if seed is not None else "seed_unset"))
    require(seed is not None, "new research training requires SEED")
    run_base.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d%H%M%S_"), dir=run_base))
    metadata = {"dataset": args.dataset, "kind": args.kind, "configuration": "2d", "patch_size": patch,
                "batch_size": batch, "epochs": 1000, "initial_lr": 0.01, "fold": fold,
                "trainer": "nnUNetTrainer", "optimizer": "SGD", "weight_decay": 3e-5,
                "momentum": 0.99, "seed": seed, "seed_policy": "python_numpy_torch_and_numpy_augmentation_worker_seeds_native_nondeterministic", "split_seed": 12345 if args.kind == "synapse" else None,
                "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
                "plans_sha256": hashlib.sha256(plans_path.read_bytes()).hexdigest(),
                "dataset_json_sha256": hashlib.sha256((raw / "dataset.json").read_bytes()).hexdigest(),
                "train": tr, "val": va, "test": sorted(test),
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "selection": "native validation EMA pseudo Dice", "status": "UNVALIDATED"}
    # 首次训练日志直接关联；续训和测试不会重写 config.json。
    if os.environ.get("JOB_LOG_FILE"):
        log_path = Path(os.environ["JOB_LOG_FILE"])
        metadata["initial_launch"] = {
            "job_log": str(log_path),
            "pid_file": os.environ.get("JOB_PID_FILE"),
            "exit_file": os.environ.get("JOB_EXIT_FILE"),
            "launch_json": str(Path("launch_records") / log_path.stem / "launch.json"),
        }
    if weight:
        metadata["pretrained_sha256"] = weight_hash
        metadata["pretrained_weight"] = str(Path(weight).resolve())
    else:
        metadata["pretrained_weight"] = None
    if args.kind == "synapse":
        from nnunetv2.training.topn_observer import config_from_env, is_synapse_dataset
        topn_config = config_from_env()
        if topn_config is not None and not is_synapse_dataset(args.dataset, dataset["labels"]):
            raise ValueError("Synapse TopN requires a Synapse dataset name and eight-organ mapping")
        metadata["topn_observation"] = topn_config
    (run / "config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(run)

if __name__ == "__main__":
    main()
