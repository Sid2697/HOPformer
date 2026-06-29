import os
import os.path as op

import numpy as np
import torch
from loguru import logger
from PIL import Image
# from pytorch3d.transforms import matrix_to_axis_angle
from common.rot import matrix_to_axis_angle
from tqdm import tqdm

import common.ld_utils as ld_utils
import common.thing as thing
from common.data_utils import denormalize_images
from common.torch_utils import pad_tensor_list
from common.xdict import xdict
from src.callbacks.process.process_generic import prepare_interfield


def prepare_data(full_seq_name, exp_key, data_keys, layers, device, task, eval_p, args=None):
    sid = full_seq_name[:3]
    view = full_seq_name[-1]
    folder_p = op.join(eval_p, full_seq_name)
    if "pose" in task and "submit_" in task:
        gt_folder = op.join("./eval_server_gt_pose", full_seq_name)
    else:
        gt_folder = folder_p
    logger.info(f"Reading keys: {data_keys}")
    batch = read_keys(gt_folder, folder_p, keys=data_keys, verbose=False)
    batch = xdict(batch)
    logger.info("Done")

    # trim the frames at the end
    # as in pred, they were a multiple of `window_size
    num_gts = len(batch["meta_info.imgname"])
    for key in data_keys:
        if "pred." in key or "targets." in key:
            batch.overwrite(key, batch[key][:num_gts])

    # assert right seq
    imgnames = batch["meta_info.imgname"]
    for imgname in imgnames:
        curr_sid, curr_seq, curr_view, _ = imgname.split("/")[-4:]
        assert full_seq_name[4:-2] == curr_seq
        assert curr_sid == sid
        assert curr_view == view

    if "pose" in task:
        batch.overwrite(
            "pred.mano.pose.r", matrix_to_axis_angle(batch["pred.mano.pose.r"])
        )
        batch.overwrite(
            "pred.mano.pose.l", matrix_to_axis_angle(batch["pred.mano.pose.l"])
        )

        logger.info("forward params")
        batch = fk_params_batch(batch, layers, device, args, flag="pred")
        batch = fk_params_batch(batch, layers, device, args, flag="targets")
        logger.info("Done")

        meta_info = batch.search("meta_info.", replace_to="")
        pred = batch.search("pred.", replace_to="")
        targets = batch.search("targets.", replace_to="")
        meta_info.overwrite("part_ids", targets["object.parts_ids"])
        meta_info.overwrite("diameter", targets["object.diameter"])

        logger.info("prepare interfield")
        targets = prepare_interfield(targets, max_dist=0.1)
        logger.info("Done")

    data = xdict()
    data.merge(pred.prefix("pred."))
    data.merge(targets.prefix("targets."))
    data.merge(meta_info.prefix("meta_info."))
    data = data.to("cpu")
    return data


def fk_params_batch(batch, layers, device, args, flag):
    mano_r = layers["right"]
    mano_l = layers["left"]
    object_tensors = layers["object_tensors"]
    batch = xdict(thing.thing2dev(dict(batch), device))
    pose_r = batch[f"{flag}.mano.pose.r"].reshape(-1, 48)
    pose_l = batch[f"{flag}.mano.pose.l"].reshape(-1, 48)
    cam_r = batch[f"{flag}.mano.cam_t.r"].view(-1, 1, 3)
    cam_l = batch[f"{flag}.mano.cam_t.l"].view(-1, 1, 3)
    cam_o = batch[f"{flag}.object.cam_t"].view(-1, 1, 3)

    out_r = mano_r(
        global_orient=pose_r[:, :3].reshape(-1, 3),
        hand_pose=pose_r[:, 3:].reshape(-1, 45),
        betas=batch[f"{flag}.mano.beta.r"].view(-1, 10),
    )

    out_l = mano_l(
        global_orient=pose_l[:, :3].reshape(-1, 3),
        hand_pose=pose_l[:, 3:].reshape(-1, 45),
        betas=batch[f"{flag}.mano.beta.l"].view(-1, 10),
    )
    query_names = batch["meta_info.query_names"]
    out_o = object_tensors.forward(
        batch[f"{flag}.object.radian"].view(-1, 1),
        batch[f"{flag}.object.rot"].view(-1, 3, 3),
        None,
        query_names,
    )
    v3d_r = out_r.vertices + cam_r
    v3d_l = out_l.vertices + cam_l
    v3d_o = out_o["v"] + cam_o
    j3d_r = out_r.joints + cam_r
    j3d_l = out_l.joints + cam_l
    out = {
        f"{flag}.mano.v3d.cam.r": v3d_r,
        f"{flag}.mano.v3d.cam.l": v3d_l,
        f"{flag}.mano.j3d.cam.r": j3d_r,
        f"{flag}.mano.j3d.cam.l": j3d_l,
        f"{flag}.object.v.cam": v3d_o,
        f"{flag}.object.v_len": out_o["v_len"],
        f"{flag}.object.diameter": out_o["diameter"],
        f"{flag}.object.parts_ids": out_o["parts_ids"],
    }
    batch.merge(out)
    return batch


def read_keys(gt_folder_p, folder_p, keys, verbose=True):
    out = {}

    if verbose:
        pbar = tqdm(keys)
    else:
        pbar = keys
    for key in pbar:
        if verbose:
            pbar.set_description(f"Loading {key}")
        if key in "inputs.img":
            # skip images
            continue
        if "targets." in key or "meta_info." in key or "inputs." in key:
            curr_folder_p = op.join(gt_folder_p, key.split(".")[0])
        else:
            curr_folder_p = op.join(folder_p, "preds")
        data_p = op.join(curr_folder_p, key + ".pt")
        # print(data_p)
        data = torch.load(data_p)
        if isinstance(data, (torch.HalfTensor, torch.cuda.HalfTensor)):
            data = data.type(torch.float32)
        out[key] = data
    return out


def save_results(out, out_dir):
    # interface.verify_interface(out)
    for seq_name, seq_data in out.items():
        out_folder = op.join(out_dir, seq_name)
        exp_key, seq_name = out_folder.split("/")[-2:]

        input_p = op.join(out_folder, "inputs")
        target_p = op.join(out_folder, "targets")
        meta_p = op.join(out_folder, "meta_info")
        pred_p = op.join(out_folder, "preds")
        img_p = op.join(out_folder, "images")

        logger.info(f"Dumping pose est results at {out_folder}")
        for key, val in seq_data.items():
            if "inputs.img" in key:
                # save images
                imgs = denormalize_images(val)
                images = (imgs.permute(0, 2, 3, 1) * 255).numpy().astype(np.uint8)
                for idx, img in tqdm(enumerate(images), total=len(images)):
                    im = Image.fromarray(img)
                    out_p = op.join(img_p, "%05d.jpg" % (idx))
                    os.makedirs(op.dirname(out_p), exist_ok=True)
                    im.save(out_p)
            else:
                if "inputs." in key:
                    out_p = op.join(input_p, key + ".pt")
                elif "targets." in key:
                    out_p = op.join(target_p, key + ".pt")
                elif "meta_info." in key:
                    out_p = op.join(meta_p, key + ".pt")
                elif "pred." in key:
                    out_p = op.join(pred_p, key + ".pt")
                else:
                    print(f"Skipping {key} of type {type(val)}")

                os.makedirs(op.dirname(out_p), exist_ok=True)
                if isinstance(
                    val, (torch.FloatTensor, torch.cuda.FloatTensor)
                ) and key not in ["pred.feat_vec"]:
                    # reduce storage requirement
                    val = val.type(torch.float16)
                print(f"Saving {key} to {out_p}")
                torch.save(val, out_p)


def std_interface(out_list):
    out_list = ld_utils.ld2dl(out_list)
    out = ld_utils.cat_dl(out_list, 0)
    for key, val in out.items():
        if isinstance(val, torch.Tensor):
            out[key] = val.squeeze()

    # verify that all keys have same length
    keys = list(out.keys())
    n = len(out["meta_info.imgname"])
    for key in keys:
        if len(out[key]) != n:
            logger.warning(
                f"Dropping non-per-sample key '{key}' (length {len(out[key])} != {n})"
            )
            del out[key]

    # sort by imgname
    imgnames = np.array(out["meta_info.imgname"])
    num_examples = len(set(out["meta_info.imgname"]))
    sort_idx = np.argsort(imgnames)
    for key, val in out.items():
        assert len(val) == len(sort_idx)
        if isinstance(val, (torch.Tensor, np.ndarray)):
            out[key] = val[sort_idx]
        elif isinstance(val, (list)):
            out[key] = [val[idx] for idx in sort_idx]
        else:
            print(f"Skipping {key} of type {type(out)}")

    # split according to camera
    imgnames = np.array(out["meta_info.imgname"])
    cam_ids = []
    all_seqs = []
    for imgname in imgnames:
        sid, seq_name, cam_id, frame = imgname.split("/")[-4:]
        all_seqs.append(seq_name)
        cam_ids.append(int(cam_id))

    assert len(set(all_seqs)) == 1
    cam_ids = np.array(cam_ids)
    all_cams = list(set(cam_ids))
    out_cam = {}
    imgnames_one = imgnames.reshape(len(all_cams), -1)
    num_examples = len(set(imgnames_one[0].tolist()))
    for cam_id in all_cams:
        sub_idx = np.where(cam_id == cam_ids)[0][:num_examples]
        curr_cam_out = {}
        for key, val in out.items():
            if isinstance(val, (torch.Tensor, np.ndarray)):
                curr_cam_out[key] = val[sub_idx]
            elif isinstance(val, (list)):
                curr_cam_out[key] = [val[idx] for idx in sub_idx]
            else:
                print(f"Skipping {key} of type {type(out)}")

            assert len(curr_cam_out[key]) == num_examples
        out_cam[f"{sid}_{seq_name}_{cam_id}"] = curr_cam_out
    return out_cam


def std_interface_multi_video(out_list):
    """
    Regroup per-batch extraction outputs into per-VIDEO sequences.

    EPIC extraction batches (default size 128) freely cross video boundaries,
    and a single video can be split across two consecutive batches. Temporal
    metrics (acc_err_pose, mdev, mdev_sym) are only meaningful when each evaluated
    folder is exactly one contiguous, time-ordered video. We therefore flatten all
    batches back to per-frame records (preserving order) and regroup by the video
    id stored in ``meta_info.imgname`` — which, for EPIC, is the per-video
    identifier and is identical for every frame of a video.

    Notes:
    - ``pred/targets.object.v.cam`` are zero-padded to the *per-batch* max vertex
      count, so a video split across two batches would have two different pad
      widths. We unpad each frame to its true ``object.v_len`` before regrouping
      so every frame of a video shares the same (true) vertex count. This also
      makes ``acc_err_pose`` (which does not unpad) padding-independent.
    - Non-batched tensors (e.g. ``meta_info.mano.faces.*``) are constant and are
      copied through unchanged.
    """
    # object-vertex tensors padded to the per-batch max vertex count
    UNPAD_WITH_VLEN = {"pred.object.v.cam", "targets.object.v.cam"}
    VLEN_KEYS = ("targets.object.v_len", "meta_info.object.v_len", "pred.object.v_len")

    # --- 1. Flatten all batches to per-frame records, preserving order ---
    records = {}    # batched keys -> list over frames of (tensor row | str)
    static = {}     # non-batched keys (constant across frames), copied once
    video_ids = []  # per-frame video id (from meta_info.imgname)

    for batch in out_list:
        batch = dict(batch)
        imgnames = batch["meta_info.imgname"]
        B = len(imgnames)

        # per-frame true object vertex count, used to unpad object.v.cam
        vlen = None
        for vk in VLEN_KEYS:
            v = batch.get(vk, None)
            if torch.is_tensor(v):
                vlen = v.view(-1).long()
                break

        for key, val in batch.items():
            if isinstance(val, list):
                records.setdefault(key, []).extend(val)
            elif torch.is_tensor(val) and val.shape[0] == B:
                rows = list(val)  # B per-frame views
                if key in UNPAD_WITH_VLEN and vlen is not None:
                    rows = [r[: int(vlen[i])] for i, r in enumerate(rows)]
                records.setdefault(key, []).extend(rows)
            else:
                # non-batched constant (e.g. mano.faces.*) or scalar metadata
                static[key] = val

        video_ids.extend(imgnames)

    # --- 2. Regroup contiguous frames that share the same video id ---
    results = {}
    n = len(video_ids)
    start = 0
    while start < n:
        end = start
        while end < n and video_ids[end] == video_ids[start]:
            end += 1
        vid = video_ids[start]
        if vid in results:
            logger.warning(
                f"Video id '{vid}' appears in multiple non-contiguous runs; "
                "frames are not stored in per-video order. Overwriting earlier run."
            )
        seg_idx = range(start, end)

        out = {}
        for key, rows in records.items():
            seg = [rows[k] for k in seg_idx]
            if torch.is_tensor(seg[0]):
                shapes = {tuple(r.shape) for r in seg}
                if len(shapes) == 1:
                    out[key] = torch.stack(seg, dim=0)
                else:
                    # variable-width (padded) rows -> re-pad to a common width;
                    # true lengths are carried separately in the *_len keys.
                    out[key] = pad_tensor_list(seg)[0]
            else:
                out[key] = list(seg)
        out.update(static)
        results[vid] = out
        start = end

    return results
