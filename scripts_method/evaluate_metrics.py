import json
import os
import sys
import glob

import torch

sys.path = ["."] + sys.path
import argparse
import os.path as op

import numpy as np
from easydict import EasyDict
from loguru import logger
from tqdm import tqdm

import common.thing as thing
from common.ld_utils import cat_dl, ld2dl
from common.xdict import xdict
from src.extraction.interface import prepare_data
from src.utils.eval_modules import eval_fn_dict



def _get_obj_cls_correct_mask(pred, targets):
    """
    Returns a boolean mask of shape (N,) saying whether object classification is correct.
    Invalid samples are marked False here; metric functions already handle validity with NaN.
    """
    pred_cls = pred["object.class_logits"].argmax(dim=-1).view(-1)
    gt_cls = targets["obj_class"].view(-1)
    correct = (pred_cls == gt_cls)

    # optional: invalidate samples that are not valid
    if "is_valid" in targets:
        correct = correct & targets["is_valid"].bool().view(-1)

    return _to_np(correct).astype(bool)

def _align_mask_to_metric(arr: np.ndarray, correct_mask: np.ndarray) -> np.ndarray:
    """
    Align a framewise correctness mask to a metric array.

    Supported:
      - arr length N      -> use mask directly
      - arr length N-2    -> use center-aligned mask[1:-1]
      - arr scalar        -> only keep if all frames are correct
    """
    arr = np.asarray(arr).reshape(-1)
    mask = np.asarray(correct_mask).reshape(-1)

    if arr.size == 0:
        return np.zeros(0, dtype=bool)

    if arr.size == mask.size:
        return mask

    if arr.size == mask.size - 2:
        return mask[1:-1]

    if arr.size == 1:
        return np.array([mask.all()], dtype=bool)

    raise ValueError(
        f"Cannot align metric of length {arr.size} with classification mask of length {mask.size}"
    )

def _mask_metric_outputs(metric_out: dict, correct_mask: np.ndarray, skip_output_keys=None):
    """
    metric_out: dict[str, tensor/ndarray]
    Replaces entries with NaN where classification is incorrect.
    """
    skip_output_keys = set() if skip_output_keys is None else set(skip_output_keys)

    masked = {}
    for k, v in metric_out.items():
        arr = _to_np(v).reshape(-1)

        if k in skip_output_keys:
            masked[k] = arr
            continue

        aligned_mask = _align_mask_to_metric(arr, correct_mask)

        arr = arr.astype(np.float64, copy=True)
        arr[~aligned_mask] = np.nan
        masked[k] = arr

    return masked

def _to_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)

def _load_prefixed_pt(folder: str, prefix: str, device):
    """
    Loads files like '{prefix}*.pt' in folder and returns dict with keys stripped.
    Example: pred.mano.pose.l.pt -> {'mano.pose.l': tensor}
    """
    out = {}
    for fp in glob.glob(op.join(folder, f"{prefix}*.pt")):
        base = op.basename(fp)
        key = base[len(prefix):]
        if key.endswith(".pt"):
            key = key[:-3]
        val = torch.load(fp, map_location="cpu")
        if torch.is_tensor(val):
            val = val.to(device)
        out[key] = val
    return out

def load_sample_bundle(sample_dir: str, device):
    """
    Supports BOTH:
      A) sample_dir/preds, sample_dir/targets, sample_dir/meta_info  (your screenshot)
      B) sample_dir/*.pt (flat: pred.*.pt, targets.*.pt, meta_info.*.pt)
    """
    preds_dir = op.join(sample_dir, "preds")
    targs_dir = op.join(sample_dir, "targets")
    meta_dir  = op.join(sample_dir, "meta_info")

    if op.isdir(preds_dir) and op.isdir(targs_dir) and op.isdir(meta_dir):
        pred = _load_prefixed_pt(preds_dir, "pred.", device)
        targets = _load_prefixed_pt(targs_dir, "targets.", device)
        meta_info = _load_prefixed_pt(meta_dir, "meta_info.", device)
    else:
        # flat layout inside sample_dir
        pred = _load_prefixed_pt(sample_dir, "pred.", device)
        targets = _load_prefixed_pt(sample_dir, "targets.", device)
        meta_info = _load_prefixed_pt(sample_dir, "meta_info.", device)

    return pred, targets, meta_info

def aggregate_metrics(all_metrics: dict):
    """
    all_metrics[sample_id][metric_key] = np.ndarray (N,)
    Returns dict[metric_key] = float nanmean over all samples
    """
    buckets = {}
    for md in all_metrics.values():
        for k, v in md.items():
            buckets.setdefault(k, []).append(_to_np(v).reshape(-1))

    agg = {}
    for k, chunks in buckets.items():
        arr = np.concatenate(chunks, axis=0)
        agg[k] = float(np.nanmean(arr, dtype=np.float64))
    return agg


def evaluate_results_from_folders(
    eval_root: str,
    metrics: list,
    eval_fn_dict: dict,
    device,
    out_folder: str,
    sample_prefix: str | None = "P",
    filter_substrings: list[str] | None = None,
    logger=None,
    args=None,
    out_name: str = "agg_metrics.json",
):
    sample_ids = []
    for name in os.listdir(eval_root):
        p = op.join(eval_root, name)
        if not op.isdir(p):
            continue
        if sample_prefix is not None and not name.startswith(sample_prefix):
            continue
        if filter_substrings:
            if not any(s in name for s in filter_substrings):
                continue
        sample_ids.append(name)
    sample_ids = sorted(sample_ids)

    os.makedirs(out_folder, exist_ok=True)

    all_metrics = {}
    with torch.no_grad():
        pbar = tqdm(sample_ids)
        for sid in pbar:
            sample_dir = op.join(eval_root, sid)
            pbar.set_description(f"Loading {sid}")
            pred, targets, meta_info = load_sample_bundle(sample_dir, device)

            cls_correct_mask = None
            cls_metric_out = None
            if args is not None and args.obj_classifier:
                cls_correct_mask = _get_obj_cls_correct_mask(pred, targets)
                cls_metric_out = eval_fn_dict["obj_class_acc"](pred, targets, meta_info)

            md = {}
            for metric in metrics:
                pbar.set_description(f"{sid}: {metric}")

                if metric == "obj_class_acc" and cls_metric_out is not None:
                    out = cls_metric_out
                else:
                    out = eval_fn_dict[metric](pred, targets, meta_info)

                if cls_correct_mask is not None and metric not in {"obj_class_acc", "mdev", "mdev_sym"}:
                    out = _mask_metric_outputs(out, cls_correct_mask)

                for k, v in out.items():
                    md[k] = _to_np(v)

            all_metrics[sid] = md

    agg_metrics = aggregate_metrics(all_metrics)

    npy_name = out_name.replace("agg_metrics", "all_metrics").replace(".json", ".npy")
    np.save(op.join(out_folder, npy_name), all_metrics, allow_pickle=True)
    with open(op.join(out_folder, out_name), "w") as f:
        json.dump(agg_metrics, f, indent=4)

    if logger:
        logger.info(f"Exported results to {out_folder}")

    return all_metrics, agg_metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--eval_p", type=str, default="")
    parser.add_argument("--split", type=str, default="")
    parser.add_argument("--setup", type=str, default="")
    parser.add_argument("--obj_classifier", action="store_true")
    parser.add_argument("--dataset", type=str, default="arctic")
    config = parser.parse_args()
    args = EasyDict(vars(config))
    return args


def main():
    args = parse_args()
    if args.obj_classifier:
        logger.warning("Object classifier is on. All metrics will be masked for correct classifications. If you want results on all samples, do NOT use --obj_classifier")
    from common.body_models import build_layers

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layers = build_layers(device, args=args)

    eval_p = args.eval_p
    exp_key = eval_p.split("/")[-2]
    split = args.split
    setup = args.setup

    if "pose" in args.task:
        metrics = [
            "aae",
            "mpjpe.ra",
            "mrrpe",
            "success_rate",
            "cdev",
            "mdev",
            "acc_err_pose",
            "adds",
            "cdev_sym",
            "mdev_sym",
        ]
        metrics += ["obj_class_acc"]
    else:
        assert False

    logger.info(f"Evaluating {exp_key} {split} on setup {setup}")
    if args.dataset == 'arctic':
        evaluate_results_from_folders(
            eval_root=eval_p,
            metrics=metrics,
            eval_fn_dict=eval_fn_dict,
            device=device,
            out_folder=eval_p.rsplit("/eval", 1)[0] + "/results",
            sample_prefix=None,
            logger=logger,
            args=args,
            out_name=f"agg_metrics_val_{setup}.json",
        )
    elif args.dataset == 'epic':
        epic_metrics = [m for m in metrics if m != "aae"]
        evaluate_results_from_folders(
            eval_root=eval_p,
            metrics=epic_metrics,
            eval_fn_dict=eval_fn_dict,
            device=device,
            out_folder=eval_p.replace("/eval_epic", "/results"),
            sample_prefix="P",
            logger=logger,
            args=args,
        )
    else:
        raise NotImplementedError(f"Dataset {args.dataset} not implemented...")


if __name__ == "__main__":
    main()
