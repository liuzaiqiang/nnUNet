"""固定权重预测后的独立评价。空类别和距离单位显式记录，不使用指标调整模型。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from PIL import Image

from preflight import LABELS, require, read_json, label_ids, image_ids
from nnunetv2.utilities.load_diagnostics import load_notice


def ratio(a, b):
    return float(a / b) if b else None


def metrics(pred, gt, spacing):
    """计算一组同空间二值掩膜；双方为空则重叠指标缺失，距离无法定义。"""
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    require(pred.shape == gt.shape, "预测与标签尺寸不一致")
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = int(pred.size - tp - fp - fn)
    result = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
              "dice": ratio(2*tp, 2*tp+fp+fn), "iou": ratio(tp, tp+fp+fn),
              "precision": ratio(tp, tp+fp), "recall": ratio(tp, tp+fn),
              "specificity": ratio(tn, tn+fp), "hard_mae": ratio(fp+fn, pred.size),
              "hd95": None, "assd": None, "empty_status": "nonempty"}
    if not pred.any() or not gt.any():
        result["empty_status"] = "both_empty" if not pred.any() and not gt.any() else ("pred_empty" if not pred.any() else "gt_empty")
        return result
    # 数组维度顺序与 spacing 一致。采用 connectivity=1、双向距离合并的 MedPy 风格定义。
    structure = generate_binary_structure(pred.ndim, 1)
    p = pred ^ binary_erosion(pred, structure=structure, border_value=0)
    g = gt ^ binary_erosion(gt, structure=structure, border_value=0)
    p_to_g = distance_transform_edt(~g, sampling=spacing)[p]
    g_to_p = distance_transform_edt(~p, sampling=spacing)[g]
    d = np.concatenate((p_to_g, g_to_p))
    result["hd95"], result["assd"] = float(np.percentile(d, 95)), float(d.mean())
    return result


def summarize(rows):
    fields = ("dice", "iou", "hd95", "assd", "precision", "recall", "specificity", "hard_mae")
    result = {"rows": len(rows), "empty_status_counts": {s: sum(r["empty_status"] == s for r in rows) for s in ("nonempty", "both_empty", "pred_empty", "gt_empty")}}
    for name in fields:
        vals = [r[name] for r in rows if r[name] is not None]
        result[name] = {"mean": float(np.mean(vals)) if vals else None, "std_population": float(np.std(vals)) if vals else None, "valid": len(vals), "undefined": len(rows)-len(vals)}
    return result


def read_case(raw, pred_dir, case, kind):
    ending = ".nii.gz" if kind == "synapse" else ".png"
    paths = [raw / "imagesTs" / (case+"_0000"+ending), raw / "labelsTs" / (case+ending), pred_dir / (case+ending)]
    if kind == "synapse":
        import SimpleITK as sitk
        images = []
        for role, p in zip(("image", "label", "prediction"), paths):
            with load_notice("evaluation." + role, p, once_key=str(p.parent)):
                images.append(sitk.ReadImage(str(p)))
        first = images[0]
        for image in images:
            require(image.GetDimension() == 3 and image.GetSize() == first.GetSize(), f"体数据尺寸不匹配: {case}")
            for name in ("GetSpacing", "GetOrigin", "GetDirection"):
                require(np.allclose(getattr(image,name)(), getattr(first,name)(), rtol=0, atol=1e-5), f"物理空间不匹配: {case} {name}")
        spacing = tuple(reversed(first.GetSpacing()))
        require(all(np.isfinite(spacing)) and min(spacing)>0, f"非法体素间距: {case}")
        img, gt, pred = [sitk.GetArrayFromImage(i) for i in images]
    else:
        with load_notice("evaluation.image", paths[0], once_key=str(paths[0].parent)):
            with Image.open(paths[0]) as f:
                img = np.asarray(f.convert("RGB")).copy()
        with load_notice("evaluation.label", paths[1], once_key=str(paths[1].parent)):
            with Image.open(paths[1]) as f:
                gt = np.asarray(f).copy()
        with load_notice("evaluation.prediction", paths[2], once_key=str(paths[2].parent)):
            with Image.open(paths[2]) as f:
                pred = np.asarray(f).copy()
        spacing = (1., 1.)
    require(gt.shape == pred.shape == (img.shape if kind == "synapse" else img.shape[:2]), f"形状不一致: {case}")
    classes = set(LABELS[kind].values())
    for a in (gt, pred):
        require(set(np.unique(a).tolist()) <= classes, f"非法预测/标签类别: {case}")
    return img, gt, pred, spacing, paths


def render_slice(img, gt, pred, out, names, kind):
    # 与参考 EMCAD utils/utils.py 的调色板构造、overlay_masks 调用及透明度一致；使用同一依赖版本。
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from segmentation_mask_overlay import overlay_masks
    out.mkdir(parents=True, exist_ok=True)
    if kind == "synapse":
        colors = ['red', 'darkorange', 'yellow', 'forestgreen', 'blue', 'purple', 'magenta', 'cyan', 'deeppink', 'chocolate', 'olive', 'deepskyblue', 'darkviolet']
        cmap = {k: mcolors.CSS4_COLORS[k] for k in sorted(mcolors.CSS4_COLORS) if k in colors[:len(names)]}
        plt.imsave(out / "image.png", img, cmap="gray")
    else:
        cmap = {"red": "#FF0000"}
        Image.fromarray(img).save(out / "image.png")
    for key, mask in (("gt", gt), ("pred", pred)):
        Image.fromarray(mask.astype(np.uint8) * (255 if kind == "colondb" else 1)).save(out / (key+".png"))
        fig = overlay_masks(img, [mask == i for i in range(1, len(names)+1)], labels=names, colors=cmap, mask_alpha=0.5)
        try:
            fig.savefig(out / (key+"_overlay.png"), bbox_inches="tight", dpi=300)
        finally:
            plt.close(fig)
    fp = (pred != gt) & (pred != 0)
    fn = (pred != gt) & (gt != 0)
    Image.fromarray(fp.astype(np.uint8)*255).save(out / "fp.png")
    Image.fromarray(fn.astype(np.uint8)*255).save(out / "fn.png")
    error = np.zeros((*gt.shape, 3), np.uint8)
    error[fp,0] = 255
    error[fn,2] = 255
    Image.fromarray(error).save(out / "error.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("prediction", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("kind", choices=LABELS)
    p.add_argument("--save-png", action="store_true")
    args = p.parse_args()
    d = read_json(args.raw / "dataset.json")
    require(d["labels"] == LABELS[args.kind], "类别映射不符")
    ending = d["file_ending"]
    ids = image_ids(args.raw / "imagesTs", ending)
    require(ids and ids == label_ids(args.raw/"labelsTs", ending) == label_ids(args.prediction, ending), "测试图像/标签/预测病例 ID 不完全一致")
    args.output.mkdir(parents=True, exist_ok=False)
    names = [name for name, value in sorted(d["labels"].items(), key=lambda item: item[1]) if value != 0]
    rows = []
    for case in sorted(ids):
        img, gt, pred, spacing, paths = read_case(args.raw, args.prediction, case, args.kind)
        for i, name in enumerate(names, 1):
            rows.append({"case_id": case, "class_id": i, "organ": name, **metrics(pred==i, gt==i, spacing)})
        # 保存引用而非复制完整医学体数据；预测本身是独立无损原生输出。
        if args.save_png:
            out = args.output / "visualization" / case
            if args.kind == "synapse":
                for index in range(img.shape[0]):
                    render_slice(img[index], gt[index], pred[index], out / f"slice_{index:04d}", names, args.kind)
            else:
                render_slice(img, gt, pred, out, names, args.kind)
    with (args.output/"per_case_class.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {"protocol": "research_v1_nonbackground_undefined_excluded", "distance_unit": "mm" if args.kind == "synapse" else "pixel", "hd95_definition": "pooled bidirectional surface distances percentile 95, connectivity 1", "assd_definition": "pooled bidirectional surface distances mean", "hard_mae": "mean absolute error of binary labels, not probabilities", "overall_case_class_macro": summarize(rows), "per_organ": {n: summarize([r for r in rows if r["organ"]==n]) for n in names}, "per_case": {c: summarize([r for r in rows if r["case_id"]==c]) for c in sorted(ids)}, "raw": str(args.raw.resolve()), "prediction": str(args.prediction.resolve())}
    (args.output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("EVALUATION", args.output)


if __name__ == "__main__":
    main()
