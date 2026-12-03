"""Synapse-only online TopN observation; external test metrics never rank or train models."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from time import monotonic
from datetime import datetime
from decimal import Decimal

from nnunetv2.paths import PROJECT_DIR, nnUNet_raw


SYNAPSE_LABELS = {"background": 0, "aorta": 1, "gallbladder": 2, "left kidney": 3,
                  "right kidney": 4, "liver": 5, "pancreas": 6, "spleen": 7, "stomach": 8}


def is_synapse_dataset(dataset_name, labels):
    """Require both the Synapse dataset name and the audited eight-organ label mapping."""
    return (isinstance(dataset_name, str)
            and re.fullmatch(r"Dataset[0-9]{3}_Synapse(?:[_-][A-Za-z0-9_-]+)?", dataset_name, re.IGNORECASE) is not None
            and labels == SYNAPSE_LABELS)


def config_from_env():
    """Rank by this epoch's internal validation pseudo Dice, not test Dice or EMA."""
    enabled = os.environ.get("TOPN_ENABLED", "0")
    if enabled not in ("0", "1"):
        raise ValueError("TOPN_ENABLED must be 0 or 1")
    if enabled == "0":
        return None
    size = int(os.environ.get("TOPN_SIZE", "6"))
    threshold = float(os.environ.get("TOPN_DICE_THRESHOLD", "0"))
    workers = int(os.environ.get("TOPN_WORKERS", "1"))
    device = os.environ.get("TOPN_DEVICE", "cuda")
    gpu = os.environ.get("TOPN_GPU", "")
    tta = os.environ.get("TOPN_DISABLE_TTA", "0")
    if size < 1 or workers < 1 or not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("invalid TopN size, threshold (percent) or workers")
    if device not in ("cpu", "cuda") or tta not in ("0", "1"):
        raise ValueError("invalid TOPN_DEVICE or TOPN_DISABLE_TTA")
    if gpu and (device != "cuda" or not re.fullmatch(r"[0-9]+", gpu)):
        raise ValueError("TOPN_GPU must be a single physical GPU index for CUDA")
    return {"size": size, "threshold_percent": threshold, "workers": workers,
            "device": device, "gpu": gpu, "disable_tta": tta == "1",
            "ranking_metric": "internal_validation_mean_fg_pseudo_dice",
            "external_split": "imagesTs/labelsTs", "protocol": "research_v1_nonbackground_undefined_excluded"}


def should_enter(score, entries, size, threshold_percent):
    """Threshold inclusive; a full board requires strictly better Dice than its tail."""
    if not math.isfinite(score) or not 0 <= score <= 1:
        return False
    return (Decimal(str(score)) * 100 >= Decimal(str(threshold_percent))
            and (len(entries) < size or score > min(x["rank_dice"] for x in entries)))


def rank_entries(entries, candidate, size):
    ranked = sorted([*entries, candidate], key=lambda x: (-x["rank_dice"], x["epoch"]))
    return ranked[:size], ranked[size:]


def checkpoint_name(epoch, dice, hd95):
    """Dice in percent, HD95 in mm for Synapse; undefined is NA."""
    d = f"{100*dice:.4f}" if dice is not None and math.isfinite(dice) else "NA"
    h = f"{hd95:.4f}" if hd95 is not None and math.isfinite(hd95) else "NA"
    return f"epoch_{epoch:03d}_dice_{d}_hd95_{h}.pth"


CANDIDATE_RE = re.compile(r"epoch_[0-9]+_dice_(?:[0-9]+\.[0-9]{4}|NA)_hd95_(?:[0-9]+\.[0-9]{4}|NA)\.pth")


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def append_history(root, row):
    with (root / "history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    fields = ("epoch", "rank_dice", "admitted", "external_dice", "external_hd95",
              "external_iou", "external_assd", "distance_unit", "status", "checkpoint", "error",
              "observation_seconds", "cases", "hd95_valid", "hd95_undefined", "report", "checkpoint_sha256")
    with (root / "history.csv").open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class TopNBoard:
    """Disk-backed dynamic ranking. A rollback archives the old trajectory, never mixes epochs."""
    def __init__(self, fold_dir, config, completed_epoch):
        self.root = Path(fold_dir) / "topn"
        self.config = config
        self.manifest = self.root / "manifest.json"
        if self.manifest.exists():
            state = json.loads(self.manifest.read_text(encoding="utf-8"))
            if state["config"] != config:
                raise RuntimeError("TopN configuration changed on resume; use a new run or archive topn explicitly")
            if state["last_epoch"] > completed_epoch:
                archive = self.root.with_name("topn_rollback_" + datetime.now().strftime("%Y%m%d%H%M%S%f"))
                self.root.rename(archive)
                print("TOPN_ROLLBACK_ARCHIVED", archive, flush=True)
        self.root.mkdir(parents=True, exist_ok=True)
        if self.manifest.exists():
            self.state = json.loads(self.manifest.read_text(encoding="utf-8"))
        else:
            self.state = {"config": config, "last_epoch": completed_epoch, "entries": []}
            atomic_json(self.manifest, self.state)
        entries = self.state["entries"]
        if len(entries) > config["size"] or any(not CANDIDATE_RE.fullmatch(x["checkpoint"])
                                               or not (self.root / x["checkpoint"]).is_file() for x in entries):
            raise RuntimeError("TopN manifest/checkpoint mismatch")
        # A crash between manifest publication and eviction may leave an extra candidate. Preserve it outside live board.
        live = {x["checkpoint"] for x in entries}
        for p in self.root.glob("epoch_*.pth"):
            if CANDIDATE_RE.fullmatch(p.name) and p.name not in live:
                orphan = self.root / "orphaned"
                orphan.mkdir(exist_ok=True)
                p.rename(orphan / (datetime.now().strftime("%Y%m%d%H%M%S%f_") + p.name))

    def process(self, epoch, score, snapshot, observe):
        """snapshot(path) writes model-only weights; observe(path, dir) returns report, never a ranking score."""
        if epoch <= self.state["last_epoch"]:
            raise RuntimeError("non-increasing TopN epoch")
        score = float(score)
        row = {"epoch": epoch, "rank_dice": score if math.isfinite(score) else None,
               "admitted": False, "status": "not_admitted", "checkpoint": None}
        if not should_enter(score, self.state["entries"], self.config["size"], self.config["threshold_percent"]):
            self.state["last_epoch"] = epoch
            atomic_json(self.manifest, self.state)
            append_history(self.root, row)
            return row
        row["admitted"] = True
        reports = self.root / "reports" / f"epoch_{epoch:03d}" / datetime.now().strftime("attempt_%Y%m%d%H%M%S%f")
        reports.mkdir(parents=True, exist_ok=False)
        row["report"] = str(reports.relative_to(self.root))
        start = monotonic()
        with tempfile.TemporaryDirectory(prefix=".candidate_", dir=self.root) as temp:
            weight = Path(temp) / "candidate.pth"
            snapshot(weight)
            before = sha256(weight)
            # Admission is already decided. External failure does not change ranking or training strategy.
            try:
                metrics = observe(weight, reports)
                # Never let an external result overwrite epoch, rank_dice or admission state.
                for key in ("external_dice", "external_hd95", "external_iou", "external_assd",
                            "distance_unit", "cases", "hd95_valid", "hd95_undefined", "report"):
                    if key in metrics:
                        row[key] = metrics[key]
                row["status"] = "observed" if row.get("external_hd95") is not None else "observed_hd95_undefined"
            except Exception as exc:
                row.update(status="observation_failed", error=f"{type(exc).__name__}: {exc}",
                           external_dice=None, external_hd95=None)
            row["observation_seconds"] = monotonic() - start
            if sha256(weight) != before:
                raise RuntimeError("read-only observation modified snapshot bytes")
            row["checkpoint"] = checkpoint_name(epoch, row.get("external_dice"), row.get("external_hd95"))
            row["checkpoint_sha256"] = before
            dest = self.root / row["checkpoint"]
            if dest.exists():
                raise RuntimeError(f"candidate exists: {dest}")
            os.replace(weight, dest)
        retained, evicted = rank_entries(self.state["entries"], row, self.config["size"])
        self.state.update(last_epoch=epoch, entries=retained)
        atomic_json(self.manifest, self.state)
        append_history(self.root, row)
        for item in evicted:
            (self.root / item["checkpoint"]).unlink()
        return row


class TopNObserver:
    """Training-side observer. Only CPU tensor copies cross into a separate inference process."""
    def __init__(self, trainer, config):
        if trainer.is_ddp or trainer.__class__.__name__ != "nnUNetTrainer" or trainer.configuration_name != "2d":
            raise RuntimeError("TopN currently supports only the audited single-device stock 2d trainer")
        if trainer.disable_checkpointing or trainer.fold == "all":
            raise RuntimeError("TopN requires checkpointing and an independent internal validation fold")
        self.config = config
        self.raw = Path(os.fspath(nnUNet_raw)) / trainer.plans_manager.dataset_name
        if not is_synapse_dataset(trainer.plans_manager.dataset_name, trainer.dataset_json["labels"]):
            raise RuntimeError("TopN is restricted to Synapse; other datasets must use native checkpoints")
        self.kind = "synapse"
        # Re-check actual case IDs using the same project preflight (including native Synapse fivefold).
        env = os.environ.copy()
        env["FOLD"] = str(trainer.fold)
        subprocess.run([sys.executable, str(PROJECT_DIR / "research/preflight.py"),
                        trainer.plans_manager.dataset_name, self.kind, "train"],
                       cwd=PROJECT_DIR, env=env, check=True)
        ending = trainer.dataset_json["file_ending"]
        self.cases = sorted(p.name[:-len(ending)] for p in (self.raw / "labelsTs").glob("*" + ending))
        inputs = sorted(p.name[:-len(ending)-5] for p in (self.raw / "imagesTs").glob("*_0000" + ending))
        if self.cases != inputs or len(self.cases) != 12:
            raise RuntimeError("TopN external images/labels do not match the required case list")
        self.board = TopNBoard(trainer.output_folder, config, trainer.current_epoch)

    @staticmethod
    def snapshot(trainer, path):
        import torch
        from torch._dynamo import OptimizedModule
        network = trainer.network
        if isinstance(network, OptimizedModule):
            network = network._orig_mod
        # No forward, optimizer, loss, backward, mode change or state loading on the training network.
        # Keep model parameters AND persistent buffers (BatchNorm etc.) as detached CPU copies.
        with torch.no_grad():
            weights = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
        torch.save({"network_weights": weights, "trainer_name": "nnUNetTrainer",
                    "init_args": {"configuration": trainer.configuration_name},
                    "inference_allowed_mirroring_axes": trainer.inference_allowed_mirroring_axes,
                    "current_epoch": trainer.current_epoch + 1,
                    "observation_only": True}, path)

    def observe(self, trainer, weight, reports):
        """Native CLI reconstructs an independent model. Evaluator reads the full external split afterward."""
        cfg = self.config
        env = os.environ.copy()
        env.update(TOPN_ENABLED="0", nnUNet_compile="false", PYTHONUNBUFFERED="1")
        if cfg["device"] == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        elif cfg["gpu"]:
            env["CUDA_VISIBLE_DEVICES"] = cfg["gpu"]
        # Temporary raw predictions are removed after each candidate; per-case metrics and child logs are retained.
        with tempfile.TemporaryDirectory(prefix=".external_", dir=reports) as temp:
            tmp = Path(temp)
            model = tmp / "model"
            fold = model / f"fold_{trainer.fold}"
            fold.mkdir(parents=True)
            for name in ("plans.json", "dataset.json"):
                shutil.copyfile(Path(trainer.output_folder_base) / name, model / name)
            shutil.copyfile(weight, fold / "candidate.pth")
            prediction = tmp / "predictions"
            report = tmp / "evaluation"
            cmd = [sys.executable, str(PROJECT_DIR / "research/native_cli.py"),
                   "nnunetv2.inference.predict_from_raw_data", "predict_entry_point_modelfolder",
                   "-i", str(self.raw / "imagesTs"), "-o", str(prediction), "-m", str(model),
                   "-f", str(trainer.fold), "-chk", "candidate.pth", "-device", cfg["device"],
                   "-npp", str(cfg["workers"]), "-nps", str(cfg["workers"]), "--disable_progress_bar"]
            if cfg["disable_tta"]:
                cmd.append("--disable_tta")
            if cfg["device"] == "cuda":
                cmd.append("--not_on_device")
            with (reports / "inference.log").open("a", encoding="utf-8") as log:
                subprocess.run(cmd, cwd=PROJECT_DIR, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            with (reports / "evaluation.log").open("a", encoding="utf-8") as log:
                subprocess.run([sys.executable, str(PROJECT_DIR / "research/evaluate_native.py"),
                                str(self.raw), str(prediction), str(report), self.kind],
                               cwd=PROJECT_DIR, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
            if sorted(summary["per_case"]) != self.cases:
                raise RuntimeError("incomplete full external evaluation")
            overall = summary["overall_case_class_macro"]
            for name in ("summary.json", "per_case_class.csv"):
                shutil.copyfile(report / name, reports / name)
            return {"external_dice": overall["dice"]["mean"], "external_hd95": overall["hd95"]["mean"],
                    "external_iou": overall["iou"]["mean"], "external_assd": overall["assd"]["mean"],
                    "distance_unit": summary["distance_unit"], "cases": len(self.cases),
                    "hd95_valid": overall["hd95"]["valid"], "hd95_undefined": overall["hd95"]["undefined"],
                    "report": str(reports.relative_to(self.board.root))}

    def on_epoch_end(self, trainer):
        epoch = trainer.current_epoch + 1
        score = float(trainer.logger.get_value("mean_fg_dice", step=-1))
        row = self.board.process(epoch, score, lambda p: self.snapshot(trainer, p),
                                 lambda p, r: self.observe(trainer, p, r))
        trainer.print_to_log_file("TOPN", json.dumps(row, ensure_ascii=False, allow_nan=False))
