"""将明确划分的公共数据转换成 nnU-Net 原生格式，不修改源文件。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from PIL import Image
import numpy as np

from preflight import LABELS, require
from nnunetv2.utilities.load_diagnostics import load_notice

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def index_files(folder):
    require(folder.is_dir(), f"目录不存在: {folder}")
    out = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in EXT:
            key = path.stem.casefold()
            require(key not in out, f"同名文件: {path}")
            require(re.fullmatch(r"[A-Za-z0-9_.-]+", key), f"不安全样本 ID: {key}")
            out[key] = path
    require(out, f"目录无样本: {folder}")
    return out

def read_rgb(path):
    with load_notice("stage.image", path, once_key=str(path.parent)):
        with Image.open(path) as f:
            return np.asarray(f.convert("RGB")).copy()

def read_mask(path):
    with load_notice("stage.label", path, once_key=str(path.parent)):
        with Image.open(path) as f:
            # RGB mask 必须是每通道一致的灰度标签；彩色标注或有损灰度不静默猜测。
            a = np.asarray(f).copy()
    if a.ndim == 3:
        require(a.shape[-1] == 3 and np.all(a[...,0] == a[...,1]) and np.all(a[...,0] == a[...,2]), f"非灰度 mask: {path}")
        a = a[...,0]
    require(a.ndim == 2 and set(np.unique(a).tolist()) <= {0, 1, 255}, f"非法二值标签: {path}")
    return (a > 0).astype(np.uint8)

def digest(array):
    return hashlib.sha256(str(array.shape).encode() + str(array.dtype).encode() + array.tobytes()).hexdigest()

def stage_colondb(source, target):
    # 只接受 EMCAD 已准备的 train/val/test 三个目录，不重新随机划分。
    split_ids = {"train": [], "val": [], "test": []}
    seen_ids, seen_images = {}, {}
    manifest = []
    for split in split_ids:
        images = index_files(source / split / "images")
        masks = index_files(source / split / "masks")
        require(images.keys() == masks.keys(), f"图像/标签 stem 不一致: {split}")
        for key, path in images.items():
            require(key not in seen_ids, f"样本 ID 跨划分重复: {key}")
            img, mask = read_rgb(path), read_mask(masks[key])
            require(img.shape[:2] == mask.shape, f"图像与标签尺寸不同: {path}")
            h = digest(img)
            require(h not in seen_images, f"解码图像内容重复: {path} 与 {seen_images.get(h)}")
            seen_ids[key], seen_images[h] = split, str(path)
            is_test = split == "test"
            img_out = target / ("imagesTs" if is_test else "imagesTr") / (key + "_0000.png")
            mask_out = target / ("labelsTs" if is_test else "labelsTr") / (key + ".png")
            # 原始 RGB PNG 不复制数据；其他格式转为无损 PNG，标签统一写入原生 0/1。
            with Image.open(path) as f:
                native_rgb = f.mode == "RGB" and path.suffix.lower() == ".png"
            if native_rgb:
                img_out.symlink_to(path.resolve())
            else:
                Image.fromarray(img).save(img_out)
            Image.fromarray(mask).save(mask_out)
            split_ids[split].append(key)
            manifest.append({"id": key, "split": split, "image": str(path.resolve()), "mask": str(masks[key].resolve()),
                             "image_sha256_decoded": h, "mask_sha256_decoded": digest(mask)})
    return split_ids, manifest, {"0": "R", "1": "G", "2": "B"}, ".png", "NaturalImage2DIO"

def stage_synapse(source, target):
    # 用户显式提供完整病例 NIfTI manifest，不从已归一化 NPZ 或 H5 假造 HU/spacing。
    import SimpleITK as sitk
    with load_notice("stage.synapse_manifest", source):
        rows = json.loads(source.read_text(encoding="utf-8"))
    require(isinstance(rows, list) and rows, "Synapse manifest 必须为非空病例数组")
    split_ids = {"train": [], "val": [], "test": []}
    seen_ids, seen_images = set(), {}
    manifest = []
    for row in rows:
        key, split = row["id"], row["split"]
        require(isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", key), "非法病例 ID")
        require(split in split_ids and key not in seen_ids, f"病例重复或划分不合法: {key}")
        paths = [Path(row[k]).expanduser() for k in ("image", "mask")]
        paths = [(source.parent / p).resolve() if not p.is_absolute() else p.resolve() for p in paths]
        require(all(p.is_file() and p.name.endswith(".nii.gz") for p in paths), f"缺少原生 NIfTI: {key}")
        with load_notice("stage.image", paths[0], once_key=str(paths[0].parent)):
            i = sitk.ReadImage(str(paths[0]))
        with load_notice("stage.label", paths[1], once_key=str(paths[1].parent)):
            g = sitk.ReadImage(str(paths[1]))
        require(i.GetDimension() == g.GetDimension() == 3 and i.GetNumberOfComponentsPerPixel() == g.GetNumberOfComponentsPerPixel() == 1, f"不是单通道 3D 病例: {key}")
        require(i.GetSize() == g.GetSize(), f"图像与标签尺寸不同: {key}")
        for name in ("GetSpacing", "GetOrigin", "GetDirection"):
            require(np.allclose(getattr(i,name)(), getattr(g,name)(), rtol=0, atol=1e-5), f"图像标签物理空间不同: {key} {name}")
        require(all(np.isfinite(i.GetSpacing())) and min(i.GetSpacing()) > 0, f"非法 spacing: {key}")
        image, mask = sitk.GetArrayFromImage(i), sitk.GetArrayFromImage(g)
        require(np.isfinite(image).all() and set(np.unique(mask).tolist()) <= set(range(9)), f"非有限 CT 或非法标签: {key}")
        h = digest(image)
        require(h not in seen_images, f"病例内容重复: {key} 与 {seen_images.get(h)}")
        seen_images[h], seen_ids = key, seen_ids | {key}
        is_test = split == "test"
        (target / ("imagesTs" if is_test else "imagesTr") / (key + "_0000.nii.gz")).symlink_to(paths[0])
        (target / ("labelsTs" if is_test else "labelsTr") / (key + ".nii.gz")).symlink_to(paths[1])
        split_ids[split].append(key)
        manifest.append({"id": key, "split": split, "image": str(paths[0]), "mask": str(paths[1]), "image_sha256_decoded": h,
                         "mask_sha256_decoded": digest(mask), "spacing_xyz": list(i.GetSpacing())})
    return split_ids, manifest, {"0": "CT"}, ".nii.gz", "SimpleITKIO"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("kind", choices=LABELS)
    p.add_argument("source", type=Path)
    args = p.parse_args()
    require(re.fullmatch(r"Dataset[0-9]{3}_[A-Za-z0-9_-]+", args.dataset), "非法数据集名称")
    raw_root, prep_root = Path(os.environ["nnUNet_raw"]), Path(os.environ["nnUNet_preprocessed"])
    raw, prep = raw_root / args.dataset, prep_root / args.dataset
    require(not raw.exists() and not prep.exists(), "目标数据集或缓存已存在；拒绝覆盖，请审计已有版本")
    raw_root.mkdir(parents=True, exist_ok=True)
    prep_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".stage_", dir=raw_root))
    tmp_prep = Path(tempfile.mkdtemp(prefix=".stage_", dir=prep_root))
    try:
        for part in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
            (work / part).mkdir()
        fn = stage_synapse if args.kind == "synapse" else stage_colondb
        ids, manifest, channels, ending, reader = fn(args.source.resolve(), work)
        if args.kind == "synapse":
            require(len(ids["train"]) == 18 and not ids["val"] and len(ids["test"]) == 12,
                    "Synapse manifest 必须为 18 train / 12 test，不手工抽取 val；原生五折由 preflight 生成")
        else:
            require(all(ids.values()), "ColonDB train/val/test 均需非空")
        dataset = {"channel_names": channels, "labels": LABELS[args.kind], "numTraining": len(ids["train"]) + len(ids["val"]),
                   "file_ending": ending, "overwrite_image_reader_writer": reader}
        (work / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
        (work / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.kind == "colondb":
            (tmp_prep / "splits_final.json").write_text(json.dumps([{"train": ids["train"], "val": ids["val"]}], indent=2), encoding="utf-8")
        # 不覆盖已有目录，异常时仅清理本程序创建的临时目录；发布两目录非事务，失败需人工处理。
        require(not raw.exists() and not prep.exists(), "发布时发现目录冲突")
        work.rename(raw)
        tmp_prep.rename(prep)
        print("STAGED", raw, prep, {k:len(v) for k,v in ids.items()})
    finally:
        for folder in (work, tmp_prep):
            if folder.exists():
                shutil.rmtree(folder)

if __name__ == "__main__":
    main()
