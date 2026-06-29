import copy
import re
import warnings

import numpy as np
import torch

import common.metrics as metrics
from common.torch_utils import unpad_vtensor

warnings.filterwarnings("ignore")

import torch

import common.torch_utils as torch_utils
from common.torch_utils import unpad_vtensor
from common.xdict import xdict
from src.utils.loss_modules import contact_deviation
from src.utils.mdev import eval_motion_deviation, eval_motion_deviation_sym
from src.utils.interfield import pytorch_knn_points_brute_force


def eval_degree(pred, targets, meta_info):
    is_valid = targets["is_valid"]

    # only evaluate on sequences with articulation
    invalid_idx = (1.0 - is_valid).long().nonzero().view(-1).cpu()

    pred_radian = pred["object.radian"].view(-1)  # radian
    gt_radian = targets["object.radian"].view(-1)  # radian
    arti_err = metrics.compute_arti_deg_error(pred_radian, gt_radian)

    # flag down sequences without articulation
    arti_err[invalid_idx] = float("nan")

    metric_dict = {}
    metric_dict["aae"] = arti_err
    return metric_dict

def eval_obj_class_acc(pred, targets, meta_info):
    is_valid = targets["is_valid"]

    if "object.class_logits" not in pred:
        nan_acc = torch.full_like(is_valid.view(-1).float(), float("nan"))
        return {"obj_cls_acc": nan_acc}

    invalid_idx = (1.0 - is_valid).long().nonzero().view(-1).cpu()

    pred_cls = pred["object.class_logits"].argmax(dim=-1).view(-1)  # [N,]
    gt_cls = targets["obj_class"].view(-1)  # [N,]
    cls_acc = (pred_cls == gt_cls).float() * 100.0

    cls_acc[invalid_idx] = float("nan")

    metric_dict = {}
    metric_dict["obj_cls_acc"] = cls_acc
    return metric_dict


def eval_mpjpe_ra(pred, targets, meta_info):
    joints3d_cam_r_gt = targets["mano.j3d.cam.r"]
    joints3d_cam_l_gt = targets["mano.j3d.cam.l"]
    joints3d_cam_r_pred = pred["mano.j3d.cam.r"]
    joints3d_cam_l_pred = pred["mano.j3d.cam.l"]
    is_valid = targets["is_valid"]
    left_valid = targets["left_valid"] * is_valid
    right_valid = targets["right_valid"] * is_valid
    num_examples = len(joints3d_cam_r_gt)

    joints3d_cam_r_gt_ra = joints3d_cam_r_gt - joints3d_cam_r_gt[:, :1, :]
    joints3d_cam_l_gt_ra = joints3d_cam_l_gt - joints3d_cam_l_gt[:, :1, :]
    joints3d_cam_r_pred_ra = joints3d_cam_r_pred - joints3d_cam_r_pred[:, :1, :]
    joints3d_cam_l_pred_ra = joints3d_cam_l_pred - joints3d_cam_l_pred[:, :1, :]
    mpjpe_ra_r = metrics.compute_joint3d_error(
        joints3d_cam_r_gt_ra, joints3d_cam_r_pred_ra, right_valid
    )
    mpjpe_ra_l = metrics.compute_joint3d_error(
        joints3d_cam_l_gt_ra, joints3d_cam_l_pred_ra, left_valid
    )

    mpjpe_ra_r = mpjpe_ra_r.mean(axis=1)
    mpjpe_ra_l = mpjpe_ra_l.mean(axis=1)

    # average over hand direction
    mpjpe_ra_h = torch.FloatTensor(np.stack((mpjpe_ra_r, mpjpe_ra_l), axis=1))
    mpjpe_ra_h = torch_utils.nanmean(mpjpe_ra_h, dim=1)

    metric_dict = xdict()
    # metric_dict["mpjpe/ra/r"] = mpjpe_ra_r
    # metric_dict["mpjpe/ra/l"] = mpjpe_ra_l
    metric_dict["mpjpe/ra/h"] = mpjpe_ra_h
    metric_dict = metric_dict.mul(1000.0).to_np()

    # assert len(metric_dict["mpjpe/ra/r"]) == num_examples
    # assert len(metric_dict["mpjpe/ra/l"]) == num_examples
    assert len(metric_dict["mpjpe/ra/h"]) == num_examples
    return metric_dict


def eval_mrrpe(pred, targets, meta_info):
    joints3d_cam_r_gt = targets["mano.j3d.cam.r"]
    joints3d_cam_l_gt = targets["mano.j3d.cam.l"]
    joints3d_cam_r_pred = pred["mano.j3d.cam.r"]
    joints3d_cam_l_pred = pred["mano.j3d.cam.l"]
    v3d_cam_gt = unpad_vtensor(targets["object.v.cam"], targets["object.v_len"])
    v3d_cam_pred = unpad_vtensor(pred["object.v.cam"], targets["object.v_len"])

    if 'part_ids' not in meta_info:
        # All points are considered as bottom part (part id = 2) because objects are rigid
        bottom_idx = [torch.ones((v3d_gt.shape[0],), dtype=torch.long) * 2 for v3d_gt in v3d_cam_gt]
    else:
        bottom_idx = meta_info["part_ids"] == 2
    bottom_idx = [bidx.nonzero().view(-1) for bidx in bottom_idx]
    v3d_root_gt = [
        v3d_gt[bidx].mean(dim=0) for v3d_gt, bidx in zip(v3d_cam_gt, bottom_idx)
    ]
    v3d_root_pred = [
        v3d_pred[bidx].mean(dim=0) for v3d_pred, bidx in zip(v3d_cam_pred, bottom_idx)
    ]

    is_valid = targets["is_valid"]
    left_valid = targets["left_valid"] * is_valid
    right_valid = targets["right_valid"] * is_valid

    root_r_gt = joints3d_cam_r_gt[:, 0]
    root_l_gt = joints3d_cam_l_gt[:, 0]
    root_r_pred = joints3d_cam_r_pred[:, 0]
    root_l_pred = joints3d_cam_l_pred[:, 0]
    v3d_root_gt = torch.stack(v3d_root_gt, dim=0)
    v3d_root_pred = torch.stack(v3d_root_pred, dim=0)

    mrrpe_rl = metrics.compute_mrrpe(
        root_r_gt, root_l_gt, root_r_pred, root_l_pred, left_valid * right_valid
    )
    mrrpe_ro = metrics.compute_mrrpe(
        root_r_gt, v3d_root_gt, root_r_pred, v3d_root_pred, right_valid * is_valid
    )
    metric_dict = xdict()
    metric_dict["mrrpe/r/l"] = mrrpe_rl
    metric_dict["mrrpe/r/o"] = mrrpe_ro
    metric_dict = metric_dict.mul(1000.0).to_np()
    return metric_dict


def eval_v2v_success(pred, targets, meta_info):
    is_valid = targets["is_valid"]

    v3d_cam_gt = unpad_vtensor(targets["object.v.cam"], targets["object.v_len"])
    v3d_cam_pred = unpad_vtensor(pred["object.v.cam"], targets["object.v_len"])

    if 'part_ids' not in meta_info:
        bottom_idx = [torch.ones((v3d_gt.shape[0],), dtype=torch.long) * 2 for v3d_gt in v3d_cam_gt]
    else:
        bottom_idx = meta_info["part_ids"] == 2
    bottom_idx = [bidx.nonzero().view(-1) for bidx in bottom_idx]

    v3d_root_gt = [v3d_gt[bidx].mean(dim=0) for v3d_gt, bidx in zip(v3d_cam_gt, bottom_idx)]
    v3d_root_pred = [v3d_pred[bidx].mean(dim=0) for v3d_pred, bidx in zip(v3d_cam_pred, bottom_idx)]

    v3d_cam_gt_ra = [v3d_gt - root[None, :] for v3d_gt, root in zip(v3d_cam_gt, v3d_root_gt)]
    v3d_cam_pred_ra = [v3d_pred - root[None, :] for v3d_pred, root in zip(v3d_cam_pred, v3d_root_pred)]

    v2v_ra = metrics.compute_v2v_dist_no_reduce(v3d_cam_gt_ra, v3d_cam_pred_ra, is_valid)

    diameters = meta_info["diameter"].cpu().numpy()
    diameters = np.asarray(diameters).reshape(-1)  # (B,) — reshape avoids 0-d for single-frame clips

    alphas = [0.03, 0.05, 0.1, 0.2, 0.3, 0.5]
    metric_dict = xdict()

    # --- existing per-threshold success-rate metrics ---
    for alpha in alphas:
        v2v_rate_ra_list = []
        for _v2v_ra, _diameter, _is_valid in zip(v2v_ra, diameters, is_valid):
            if bool(_is_valid):
                v2v_rate_ra = (_v2v_ra < _diameter * alpha).astype(np.float32)
                v2v_rate_ra_list.append(float(v2v_rate_ra.mean()))
            else:
                v2v_rate_ra_list.append(float("nan"))
        metric_dict[f"success_rate/{alpha:.2f}"] = np.array(v2v_rate_ra_list, dtype=np.float32)

    auc_alphas = np.arange(0.01, 0.21, 0.01, dtype=np.float32)
    curve = []
    for alpha in auc_alphas:
        v2v_rate_ra_list = []
        for _v2v_ra, _diameter, _is_valid in zip(v2v_ra, diameters, is_valid):
            if bool(_is_valid):
                v2v_rate_ra = (_v2v_ra < _diameter * alpha).astype(np.float32)
                v2v_rate_ra_list.append(float(v2v_rate_ra.mean()))
            else:
                v2v_rate_ra_list.append(float("nan"))
        curve.append(np.array(v2v_rate_ra_list, dtype=np.float32))
    curve = np.stack(curve, axis=0)  # (K, B)

    auc = np.trapz(curve, x=auc_alphas, axis=0) / (auc_alphas[-1] - auc_alphas[0])
    metric_dict["success_rate_auc/0.01-0.20_step0.01"] = auc.astype(np.float32)

    # percentage
    metric_dict = metric_dict.mul(100.0).to_np()
    return metric_dict


def eval_contact_deviation_sym(pred, targets, meta_info):
    # Prefer pred["object.v_len"] if you have it; otherwise fall back to targets.
    obj_v_len = pred.get("object.v_len", targets.get("object.v_len", None))

    cd_ro = contact_deviation_nearest_pred_obj(
        pred_v3d_o=pred["object.v.cam"],
        pred_v3d_h=pred["mano.v3d.cam.r"],
        dist_ho_gt=targets["dist.ro"],
        idx_ho_gt=targets["idx.ro"],         # kept for compatibility; ignored
        is_valid=targets["is_valid"],
        hand_valid=targets["right_valid"],
        obj_v_len=obj_v_len,
    )

    cd_lo = contact_deviation_nearest_pred_obj(
        pred_v3d_o=pred["object.v.cam"],
        pred_v3d_h=pred["mano.v3d.cam.l"],
        dist_ho_gt=targets["dist.lo"],
        idx_ho_gt=targets["idx.lo"],         # kept for compatibility; ignored
        is_valid=targets["is_valid"],
        hand_valid=targets["left_valid"],
        obj_v_len=obj_v_len,
    )

    cd_ho = torch.stack((cd_ro, cd_lo), dim=1)
    cd_ho = torch_utils.nanmean(cd_ho, dim=1)

    metric_dict = xdict()
    metric_dict["cdev_sym/ho"] = cd_ho
    metric_dict = metric_dict.mul(1000)  # mm
    return metric_dict


def contact_deviation_nearest_pred_obj(
    pred_v3d_o,
    pred_v3d_h,
    dist_ho_gt,
    idx_ho_gt,          # unused (kept so you can replace the old function easily)
    is_valid,
    hand_valid,
    obj_v_len=None,
    contact_dist=3e-3,  # 3mm in meters
):
    """
    Symmetry-robust contact deviation:
    - Use GT distances (dist_ho_gt) ONLY to decide which hand vertices are in contact.
    - For those vertices, measure distance from predicted hand vertex -> nearest predicted object vertex.
    Returns: [B] mean distance (meters), NaN if invalid/no contacts.
    """
    # Sample-level validity mask like your original code
    valid = hand_valid.clone() * is_valid
    invalid_b = (1 - valid).nonzero(as_tuple=False)[:, 0]  # batch indices

    # 1-NN from predicted hand vertices to predicted object vertices
    # P1 = hand vertices (dense), P2 = object vertices (maybe padded, so pass obj_v_len if available)
    knn_dists_sq, _, _ = pytorch_knn_points_brute_force(
        pred_v3d_h, pred_v3d_o,
        None, obj_v_len,
        K=1, return_nn=True
    )
    dists = knn_dists_sq.sqrt()[:, :, 0]  # [B, Vhand] in meters

    # Mask invalid samples + non-contact GT vertices with NaN, then nanmean over vertices
    if invalid_b.numel() > 0:
        dists[invalid_b] = float("nan")

    dists[dist_ho_gt > contact_dist] = float("nan")

    # Per-sample mean over contacting vertices (meters)
    return torch_utils.nanmean(dists, dim=1)


def eval_contact_deviation(pred, targets, meta_info):
    cd_ro = contact_deviation(
        pred["object.v.cam"],
        pred["mano.v3d.cam.r"],
        targets["dist.ro"],
        targets["idx.ro"],
        targets["is_valid"],
        targets["right_valid"],
    )

    cd_lo = contact_deviation(
        pred["object.v.cam"],
        pred["mano.v3d.cam.l"],
        targets["dist.lo"],
        targets["idx.lo"],
        targets["is_valid"],
        targets["left_valid"],
    )
    cd_ho = torch.stack((cd_ro, cd_lo), dim=1)
    cd_ho = torch_utils.nanmean(cd_ho, dim=1)

    metric_dict = xdict()
    # metric_dict["cdev/ro"] = cd_ro
    # metric_dict["cdev/lo"] = cd_lo
    metric_dict["cdev/ho"] = cd_ho
    metric_dict = metric_dict.mul(1000)  # mm
    return metric_dict


def compute_error_accel_chamfer_spatial(points_gt, points_pred, fps=30.0, chunk_size=1024):
    """
    Computes a symmetry/ordering-agnostic acceleration error that is still
    spatially aware by performing Chamfer-style NN matching in 3D POSITION space,
    then measuring ACCELERATION disagreement on the matched points.

    Args:
        points_gt (NxVx3).
        points_pred (NxVx3).
        fps (float).
        chunk_size (int): chunk size for torch.cdist to avoid OOM.

    Returns:
        error_accel (N-2): per-timestep symmetric NN accel error (m/s^2).
    """

    h = 1 / fps  # stencil width

    # (N-2)xVx3   m/s^2
    accel_gt = (points_gt[:-2] - 2 * points_gt[1:-1] + points_gt[2:]) / (h**2)
    accel_pred = (points_pred[:-2] - 2 * points_pred[1:-1] + points_pred[2:]) / (h**2)

    # Use positions at the CENTER frame for matching (aligns with centered accel)
    pos_gt = points_gt[1:-1]      # (N-2)xVx3
    pos_pred = points_pred[1:-1]  # (N-2)xVx3

    acc_err = chamfer_accel_by_pos(pos_pred, pos_gt, accel_pred, accel_gt, chunk_size=chunk_size)
    return acc_err


def chamfer_accel_by_pos(pos_x, pos_y, acc_x, acc_y, chunk_size=1024):
    """
    Symmetric Chamfer-style error:
      - nearest neighbors are computed in POSITION space (pos_x <-> pos_y)
      - per-pair cost is L2 distance in ACCELERATION space (acc_x <-> acc_y)

    Args:
        pos_x: (B, P, 3)
        pos_y: (B, Q, 3)
        acc_x: (B, P, 3)
        acc_y: (B, Q, 3)

    Returns:
        (B,) mean symmetric accel error (m/s^2)
    """

    B, P, _ = pos_x.shape
    _, Q, _ = pos_y.shape

    # x -> y : for each x point, find NN in y by POSITION, compare ACCEL
    errs_x = []
    for i in range(0, P, chunk_size):
        px = pos_x[:, i : i + chunk_size]                      # (B, c, 3)
        ax = acc_x[:, i : i + chunk_size]                      # (B, c, 3)

        d = torch.cdist(px, pos_y)                             # (B, c, Q)
        nn = d.argmin(dim=2)                                   # (B, c)

        nn_exp = nn.unsqueeze(-1).expand(-1, -1, 3)            # (B, c, 3)
        ay = torch.gather(acc_y, dim=1, index=nn_exp)          # (B, c, 3)

        errs_x.append(torch.norm(ax - ay, dim=2))              # (B, c)
    errs_x = torch.cat(errs_x, dim=1)                          # (B, P)
    err_xy = torch.mean(errs_x, dim=1)                         # (B,)

    # y -> x : for each y point, find NN in x by POSITION, compare ACCEL
    errs_y = []
    for j in range(0, Q, chunk_size):
        py = pos_y[:, j : j + chunk_size]                      # (B, c, 3)
        ay = acc_y[:, j : j + chunk_size]                      # (B, c, 3)

        d = torch.cdist(py, pos_x)                             # (B, c, P)
        nn = d.argmin(dim=2)                                   # (B, c)

        nn_exp = nn.unsqueeze(-1).expand(-1, -1, 3)            # (B, c, 3)
        ax = torch.gather(acc_x, dim=1, index=nn_exp)          # (B, c, 3)

        errs_y.append(torch.norm(ay - ax, dim=2))              # (B, c)
    errs_y = torch.cat(errs_y, dim=1)                          # (B, Q)
    err_yx = torch.mean(errs_y, dim=1)                         # (B,)

    return 0.5 * (err_xy + err_yx)


def compute_error_accel(joints_gt, joints_pred, fps=30.0):
    """
    Computes acceleration error:
        First apply a center difference filter [1, -2, 1] along the seq
        Then divided by the stencil with h^2 where h =1/fps (second)
    Note that for each frame that is not visible, three entries in the
    acceleration error should be zero'd out.
    Args:
        joints_gt (Nx14x3).
        joints_pred (Nx14x3).
        vis (N).
    Returns:
        error_accel (N-2).

    Modified from: https://github.com/mkocabas/VIBE/blob/master/lib/utils/eval_utils.py#L22
    Note: VIBE does not divide by the stencil h^2, so their results are not in mm instead of m/s^2
    """

    h = 1 / fps  # stencil width

    # (N-2)x14x3
    # m/s^2
    accel_gt = (joints_gt[:-2] - 2 * joints_gt[1:-1] + joints_gt[2:]) / (h**2)
    accel_pred = (joints_pred[:-2] - 2 * joints_pred[1:-1] + joints_pred[2:]) / (h**2)
    normed = torch.norm(accel_pred - accel_gt, dim=2)
    acc_err = torch.mean(normed, dim=1)
    return acc_err


def _epic_frame_numbers(targets, num_frames):
    """Per-frame native EPIC frame index, used to detect non-consecutive frames
    (EPIC drops frames where hand detection failed, so adjacent dump entries are
    not always temporally adjacent). Prefers the explicit ``frame_num`` target;
    falls back to parsing ``frame_<N>`` out of ``img_path``. Returns an int
    ``np.ndarray`` of length ``num_frames``, or ``None`` if unavailable.
    """
    fn = targets.get("frame_num", None)
    if fn is not None:
        arr = fn.detach().cpu().numpy() if torch.is_tensor(fn) else np.asarray(fn)
        arr = arr.reshape(-1)
        if arr.shape[0] == num_frames:
            return arr.astype(np.int64)
    paths = targets.get("img_path", None)
    if paths is not None and len(paths) == num_frames:
        out = []
        for p in paths:
            m = re.search(r"frame_(\d+)", str(p))
            if m is None:
                return None
            out.append(int(m.group(1)))
        return np.asarray(out, dtype=np.int64)
    return None


def eval_acc_pose(pred, targets, meta_info):
    gt_vo = targets["object.v.cam"]
    gt_vr = targets["mano.v3d.cam.r"]
    gt_vl = targets["mano.v3d.cam.l"]

    pred_vo = pred["object.v.cam"]
    pred_vr = pred["mano.v3d.cam.r"]
    pred_vl = pred["mano.v3d.cam.l"]

    num_frames = gt_vo.shape[0]

    # Acceleration needs a 3-frame stencil; for sequences shorter than that
    # (e.g. single-frame EPIC videos), return NaNs with the same shapes the
    # full path would produce (acc/h padded to num_frames; acc/o(_sym) of
    # length num_frames-2). Avoids the `len(acc/h) == num_frames` assertion.
    if num_frames < 3:
        metric_dict = xdict()
        metric_dict["acc/h"] = np.full((num_frames,), np.nan, dtype=np.float32)
        metric_dict["acc/o"] = np.full((max(num_frames - 2, 0),), np.nan, dtype=np.float32)
        metric_dict["acc/o_sym"] = np.full((max(num_frames - 2, 0),), np.nan, dtype=np.float32)
        return metric_dict

    # hand roots
    pred_root_r = pred["mano.j3d.cam.r"][:, :1]
    pred_root_l = pred["mano.j3d.cam.l"][:, :1]
    gt_root_r = targets["mano.j3d.cam.r"][:, :1]
    gt_root_l = targets["mano.j3d.cam.l"][:, :1]

    # object roots
    if 'object.parts_ids' in targets:
        parts_ids = targets["object.parts_ids"]
        bottom_idx = parts_ids[0] == 2
    else:
        bottom_idx = torch.ones((gt_vo.shape[1],), dtype=torch.bool)  # all vertices are bottom if no part info
    gt_root_o = gt_vo[:, bottom_idx].mean(dim=1)[:, None, :]
    pred_root_o = pred_vo[:, bottom_idx].mean(dim=1)[:, None, :]

    # root relative (num_frames, num_verts, 3)
    gt_vr_ra = gt_vr - gt_root_r
    gt_vl_ra = gt_vl - gt_root_l
    gt_vo_ra = gt_vo - gt_root_o

    # root relative (num_frames, num_verts, 3)
    pred_vr_ra = pred_vr - pred_root_r
    pred_vl_ra = pred_vl - pred_root_l
    pred_vo_ra = pred_vo - pred_root_o

    # Frame rate used to turn the finite-difference displacement into the
    # acceleration ("smoothness") error. EPIC is detected by the per-frame
    # 'img_path' key (ARCTIC targets do not carry it).
    #
    # ARCTIC is uniformly sampled at 30 fps, so acc/* are physical (m/s^2).
    #
    # EPIC CAVEAT (read before interpreting EPIC acc/* numbers):
    #   EPIC clips are NOT uniformly sampled. Native video fps is mixed across
    #   videos (50 / 59.94 / 29.97 / 47.95) and frames are dropped wherever hand
    #   detection failed, so only ~41% of consecutive frames are truly adjacent
    #   (the rest are 2-8+ native frames apart). We deliberately keep a FIXED
    #   convention of 15 fps with a uniform-dt stencil. The resulting EPIC acc/*
    #   values are therefore a self-consistent SMOOTHNESS SCORE for *relative*
    #   method comparison only -- they are NOT physical m/s^2, and must not be
    #   compared against ARCTIC acc/* or read as absolute accelerations. The
    #   15 fps value is held fixed so results stay comparable with previously
    #   reported numbers; changing it would rescale every EPIC acc value.
    fps_ = 15.0 if 'img_path' in targets.keys() else 30.0
    acc_r = compute_error_accel(gt_vr_ra, pred_vr_ra, fps=fps_)
    acc_l = compute_error_accel(gt_vl_ra, pred_vl_ra, fps=fps_)
    acc_o = compute_error_accel(gt_vo_ra, pred_vo_ra, fps=fps_)
    acc_o_sym = compute_error_accel_chamfer_spatial(gt_vo_ra, pred_vo_ra, fps=fps_)

    is_valid = targets["is_valid"]
    left_valid = targets["left_valid"] * is_valid
    right_valid = targets["right_valid"] * is_valid

    is_valid = is_valid.cpu().numpy()
    left_valid = left_valid.cpu().numpy()
    right_valid = right_valid.cpu().numpy()

    # acc of time step t is valid if {t-1, t, t+1} are valid
    acc_valid_r = (
        np.convolve(right_valid, np.ones(3), mode="valid").astype(np.int64) == 3
    )
    acc_valid_l = (
        np.convolve(left_valid, np.ones(3), mode="valid").astype(np.int64) == 3
    )
    acc_valid_o = np.convolve(is_valid, np.ones(3), mode="valid").astype(np.int64) == 3

    # EPIC adjacency gate: clips are sampled at native frame rate but DROP frames
    # wherever hand detection failed, so consecutive dump entries are not always
    # temporally adjacent. The acceleration stencil uses a FIXED dt (15 fps); a
    # 2nd difference taken across a dropped-frame gap explodes (~gap^2) and
    # dominates the mean. Restrict acceleration to triples of CONSECUTIVE native
    # frames. ARCTIC carries no 'img_path' (uniformly sampled) -> unaffected.
    if "img_path" in targets:
        frame_nums = _epic_frame_numbers(targets, num_frames)
        if frame_nums is not None:
            step = np.diff(frame_nums)  # (num_frames-1,)
            # acc index t spans frames {t, t+1, t+2}; keep iff both steps == 1
            adjacent = (step[:-1] == 1) & (step[1:] == 1)  # (num_frames-2,)
            acc_valid_r = acc_valid_r & adjacent
            acc_valid_l = acc_valid_l & adjacent
            acc_valid_o = acc_valid_o & adjacent

    # set invalid acc to nan
    acc_r[~acc_valid_r] = float("nan")
    acc_l[~acc_valid_l] = float("nan")
    acc_o[~acc_valid_o] = float("nan")
    acc_o_sym[~acc_valid_o] = float("nan")

    # average by hands
    acc_h = torch.stack((acc_r, acc_l), dim=1)
    acc_h = torch_utils.nanmean(acc_h, dim=1)

    # pad nan to start and end of tensor
    acc_r = torch.cat(
        (torch.tensor([float("nan")]).to(acc_r.device), acc_r, torch.tensor([float("nan")]).to(acc_r.device))
    )
    acc_l = torch.cat(
        (torch.tensor([float("nan")]).to(acc_l.device), acc_l, torch.tensor([float("nan")]).to(acc_l.device))
    )
    acc_h = torch.cat(
        (torch.tensor([float("nan")]).to(acc_h.device), acc_h, torch.tensor([float("nan")]).to(acc_h.device))
    )

    metric_dict = xdict()
    # metric_dict["acc/r"] = acc_r
    # metric_dict["acc/l"] = acc_l
    metric_dict["acc/h"] = acc_h
    metric_dict["acc/o"] = acc_o
    metric_dict["acc/o_sym"] = acc_o_sym
    metric_dict = metric_dict.to_np()  # m/s^2

    # assert metric_dict["acc/r"].shape[0] == num_frames
    # assert metric_dict["acc/l"].shape[0] == num_frames
    assert metric_dict["acc/h"].shape[0] == num_frames
    return metric_dict


def _adds_distance_oneway(pred_pts: torch.Tensor,
                          gt_pts: torch.Tensor,
                          chunk_size: int | None = None) -> torch.Tensor:
    """
    One-way ADD-S distance:
      mean_{p in pred} min_{g in gt} ||p - g||_2

    pred_pts: (N, 3)
    gt_pts:   (M, 3)  (often M=N)
    returns: torch scalar
    """
    if chunk_size is None or pred_pts.shape[0] <= chunk_size:
        D = torch.cdist(pred_pts, gt_pts)          # (N, M)
        return D.min(dim=1).values.mean()          # (N,) -> scalar

    # chunked to reduce peak memory
    mins = []
    for i in range(0, pred_pts.shape[0], chunk_size):
        chunk = pred_pts[i:i + chunk_size]         # (C, 3)
        D = torch.cdist(chunk, gt_pts)             # (C, M)
        mins.append(D.min(dim=1).values)           # (C,)
    return torch.cat(mins, dim=0).mean()


def adds_distance(pred_pts: torch.Tensor,
                  gt_pts: torch.Tensor,
                  bidirectional: bool = False,
                  chunk_size: int | None = None) -> torch.Tensor:
    """
    ADD-S distance. If bidirectional=True, returns 0.5*(pred->gt + gt->pred).
    """
    d1 = _adds_distance_oneway(pred_pts, gt_pts, chunk_size=chunk_size)
    if not bidirectional:
        return d1
    d2 = _adds_distance_oneway(gt_pts, pred_pts, chunk_size=chunk_size)
    return 0.5 * (d1 + d2)


def eval_adds(pred, targets, meta_info,
              root_align: bool = True,
              bidirectional: bool = False,
              chunk_size: int | None = None):
    """
    Returns per-sample ADD-S distances (NaN for invalid samples).

    If root_align=True: subtracts a per-sample "root" from GT and pred separately
    (same behavior as your v2v_ra pipeline: translation removed).
    """
    is_valid = targets["is_valid"]

    v3d_cam_gt = unpad_vtensor(targets["object.v.cam"], targets["object.v_len"])
    v3d_cam_pred = unpad_vtensor(pred["object.v.cam"], targets["object.v_len"])

    if root_align:
        if "part_ids" not in meta_info:
            # NOTE: this effectively uses centroid (all vertices) as root, consistent with your current default.
            bottom_idx = [
                torch.ones((v3d_gt.shape[0],), dtype=torch.long, device=v3d_gt.device) * 2
                for v3d_gt in v3d_cam_gt
            ]
        else:
            bottom_idx = meta_info["part_ids"] == 2

        bottom_idx = [bidx.nonzero().view(-1) for bidx in bottom_idx]

        v3d_root_gt = [v_gt[b].mean(dim=0) for v_gt, b in zip(v3d_cam_gt, bottom_idx)]
        v3d_root_pr = [v_pr[b].mean(dim=0) for v_pr, b in zip(v3d_cam_pred, bottom_idx)]

        v3d_eval_gt = [v_gt - r[None, :] for v_gt, r in zip(v3d_cam_gt, v3d_root_gt)]
        v3d_eval_pr = [v_pr - r[None, :] for v_pr, r in zip(v3d_cam_pred, v3d_root_pr)]
        key = "adds_ra"
    else:
        v3d_eval_gt = v3d_cam_gt
        v3d_eval_pr = v3d_cam_pred
        key = "adds"

    adds_list = []
    for v_gt, v_pr, valid in zip(v3d_eval_gt, v3d_eval_pr, is_valid):
        if not bool(valid):
            adds_list.append(float("nan"))
            continue

        d = adds_distance(v_pr, v_gt, bidirectional=bidirectional, chunk_size=chunk_size)
        adds_list.append(float(d.detach().cpu().item()))

    metric_dict = xdict()
    metric_dict[key] = np.array(adds_list, dtype=np.float32)
    metric_dict = metric_dict.to_np()
    return metric_dict

def eval_adds_success(pred, targets, meta_info,
                      root_align: bool = True,
                      bidirectional: bool = False,
                      chunk_size: int | None = None,
                      alphas=[0.03, 0.05, 0.1, 0.2, 0.3, 0.5]):
    # per-sample scalar distance
    adds_dict = eval_adds(pred, targets, meta_info,
                          root_align=root_align,
                          bidirectional=bidirectional,
                          chunk_size=chunk_size)
    key = "adds_ra" if root_align else "adds"
    adds = adds_dict[key]  # (B,) float32 with NaNs (numpy)

    diameters = meta_info["diameter"].squeeze().detach().cpu().numpy()  # (B,)

    metric_dict = xdict()

    # --- existing per-threshold success metrics ---
    for alpha in alphas:
        thr = diameters * alpha
        success = (adds < thr).astype(np.float32)
        success[np.isnan(adds)] = np.nan
        metric_dict[f"adds_success/{alpha:.2f}"] = success * 100.0

    # --- AUC over thresholds 0.01 to 0.5 with step size 0.1 (plus 0.01) ---
    # Interpreted as: [0.01, 0.1, 0.2, 0.3, 0.4, 0.5]
    # auc_alphas = np.array([0.01, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32)
    auc_alphas = np.arange(0.01, 0.21, 0.01, dtype=np.float32)

    # success_curve: (K, B)
    success_curve = []
    for a in auc_alphas:
        thr = diameters * a
        s = (adds < thr).astype(np.float32)
        s[np.isnan(adds)] = np.nan
        success_curve.append(s)
    success_curve = np.stack(success_curve, axis=0)

    # AUC per sample; normalize by alpha range so result is in [0, 1], then scale to %
    auc = np.trapz(success_curve, x=auc_alphas, axis=0) / (auc_alphas[-1] - auc_alphas[0])
    metric_dict["adds_success_auc/0.01-0.20_step0.01"] = auc * 100.0

    return metric_dict.to_np()


eval_fn_dict = {
    "aae": eval_degree,
    "mpjpe.ra": eval_mpjpe_ra,
    "mrrpe": eval_mrrpe,
    "success_rate": eval_v2v_success,
    "adds": eval_adds_success,
    "cdev": eval_contact_deviation,
    "cdev_sym": eval_contact_deviation_sym,
    "mdev": eval_motion_deviation,
    "mdev_sym": eval_motion_deviation_sym,
    "acc_err_pose": eval_acc_pose,
    "obj_class_acc": eval_obj_class_acc,
}
