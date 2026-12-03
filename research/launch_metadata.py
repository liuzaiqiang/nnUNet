"""Capture explicit launch provenance without importing torch or reading dataset pixels."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
from datetime import datetime

PACKAGES = ("nnunetv2", "torch", "torchvision", "numpy", "scipy", "scikit-learn",
            "batchgenerators", "batchgeneratorsv2", "dynamic-network-architectures",
            "acvl-utils", "SimpleITK", "nibabel", "blosc2", "safetensors",
            "segmentation-mask-overlay", "matplotlib", "pillow", "timm")


def probe(argv):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=5, check=False)
        return {"returncode": p.returncode, "stdout": p.stdout.strip(),
                "error": p.stderr.strip() if p.returncode else None}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"returncode": None, "stdout": None, "error": str(exc)}


def package_versions():
    result = {}
    for name in PACKAGES:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def file_reference(path, hash_file=False):
    p = Path(path)
    if not p.is_file():
        return None
    info = {"path": str(p.resolve()), "bytes": p.stat().st_size,
            "mtime_ns": p.stat().st_mtime_ns}
    if hash_file:
        with p.open("rb") as f:
            info["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return info


def build_record(settings, command, evaluation):
    root = Path(settings["PROJECT_DIR"])
    raw = Path(settings["nnUNet_raw"]) / settings["NATIVE_DATASET"]
    prep = Path(settings["nnUNet_preprocessed"]) / settings["NATIVE_DATASET"]
    run = Path(settings["RUN_DIR"]) if settings.get("RUN_DIR") else None
    source = {
        "dataset_json": file_reference(raw / "dataset.json", True),
        "plans": file_reference(prep / "nnUNetPlans.json", True),
        "split": file_reference(prep / "splits_final.json", True),
        "fingerprint": file_reference(prep / "dataset_fingerprint.json", True),
        "training_config": file_reference(run / "config.json", True) if run else None,
    }
    training_config = {}
    if run and (run / "config.json").is_file():
        training_config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    checkpoint = settings.get("SELECTED_CHECKPOINT")
    if checkpoint:
        source["selected_checkpoint"] = file_reference(checkpoint, True)
    return {
        "schema_version": 1,
        "recorded_at": datetime.now().astimezone().isoformat(),
        "settings": settings,
        "training_seed": training_config.get("seed"),
        "training_git_commit": training_config.get("git_commit"),
        "command_argv": command,
        "evaluation_argv": evaluation or None,
        "source_files": source,
        "environment": {
            "hostname": socket.gethostname(), "platform": platform.platform(),
            "python_executable": sys.executable, "python_version": sys.version,
            "python_prefix": sys.prefix, "packages": package_versions(),
            "gpu_inventory": probe(["nvidia-smi",
                "--query-gpu=index,uuid,name,driver_version,memory.total",
                "--format=csv,noheader,nounits"]),
            "git_commit": probe(["git", "-C", str(root), "rev-parse", "HEAD"]),
            "git_branch": probe(["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"]),
            "git_tracked_status": probe(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"]),
        },
    }


def atomic_json(path, data):
    path = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".launch_", delete=False) as f:
            tmp = Path(f.name)
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main():
    output, local, *args = sys.argv[1:]
    boundary = args.index("--")
    settings = dict(item.split("=", 1) for item in args[:boundary])
    command = args[boundary + 1:]
    evaluation = []
    if "--research-evaluation-command" in command:
        i = command.index("--research-evaluation-command")
        command, evaluation = command[:i], command[i + 1:]
    record = build_record(settings, command, evaluation)
    atomic_json(output, record)
    if local:
        atomic_json(local, record)
    print("[LAUNCH_METADATA]", json.dumps(record, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
