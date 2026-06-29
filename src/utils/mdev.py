import numpy as np
import torch

import common.torch_utils as torch_utils
from common.xdict import xdict


def find_windows(dist, dist_idx, vo, contact_thres, window_thres):
    # find windows with at least `window_thres` frames in continuous contact
    # dist: closest distance of each MANO vertex to object for every frame, (num_frames, 778)
    # dist_idx: closest object vertex id of each MANO vertex to object for every frame, (num_frames, 778)
    # vo: object vertices in a static frame, (num_obj_verts, 3)
    # contact_thres: threshold for contact
    # window_thres: threshold for window length

    # return: windows tensor in shape (num_windows, 4) where each window is [m, n, i, j]
    # m: start frame
    # n: end frame
    # i: hand vertex id
    # j: object vertex id

    assert isinstance(dist, (torch.Tensor))
    assert isinstance(dist_idx, (torch.Tensor))
    num_frames, num_verts = dist.shape
    contacts = (dist < contact_thres).bool()

    # find MANO vertices that are in contact for at least `window_thres` frames (not necessarily continuous at this point)
    # the goal is to reduce number ofM MANO vertices to search
    verts_ids = (contacts.long().sum(dim=0) >= window_thres).nonzero().view(-1).tolist()
    windows = []
    # search for each potential MANO vertex id
    for vidx in verts_ids:
        window_s = None
        window_e = None
        prev_in_contact = False
        # loop along time dimension
        for fidx in range(num_frames):
            if not prev_in_contact and contacts[fidx, vidx]:
                # if prev not in contact, and current in contact
                # this indicates the start of a window
                window_s = fidx  # start of window
                prev_in_contact = True
            elif prev_in_contact and contacts[fidx, vidx]:
                # if prev in contact, and current in contact
                # inside contact window
                continue
            elif not prev_in_contact and not contacts[fidx, vidx]:
                # if prev not in contact, and current not in contact
                # gaps between contact windows
                continue
            elif prev_in_contact and not contacts[fidx, vidx]:
                # prev in contact, current not in contact
                # end of contact window
                # window found: [window_s, window_e] (inclusive)
                window_e = fidx - 1  # end of window
                prev_in_contact = False  # reset
                # skip len(window) < window_thres
                if window_e - window_s + 1 < window_thres:
                    continue

                # remove windows with sliding finger along object surface
                # check max distance of object vertices matched to hand vertex i
                # if > 3mm skip this in windows
                j_list = dist_idx[
                    window_s : window_e + 1, vidx
                ]  # object vertex ids that are closest to hand vertex vidx within window
                vj = vo[
                    j_list
                ]  # object vertices closest to hand vertex vidx within window
                cdist = (
                    torch.cdist(vj.float(), vj.float()).cpu().numpy()
                )  # check if they are nearby in a canonical static frame
                triu_idx = torch.triu_indices(window_thres, window_thres)
                cdist[triu_idx[0, :], triu_idx[1, :]] = float(
                    "nan"
                )  # remove upper triangle (duplicates)
                mean_dist = np.nanmean(
                    cdist.reshape(-1)
                )  # average distance between object vertices

                # mano vertex vidx has slided along object surface
                if mean_dist > contact_thres:
                    continue
                else:
                    # find the most frequent object vertex id to match hand vertex vidx
                    jidx = int(torch.mode(j_list)[0])
                windows.append([window_s, window_e, vidx, jidx])
            else:
                assert False

    # verify each window has continuous contact and is the biggest
    for window in windows:
        m, n, i, _ = window

        # continuous contact inside the window
        assert contacts[m : n + 1, i].all()

        # check if the window is the biggest (maximal), boundary-safe
        if m > 0:
            assert not contacts[m - 1, i]
        if n + 1 < num_frames:
            assert not contacts[n + 1, i]

    return windows


def find_windows_wrapper(dist, dist_idx, vo, contact_thres, window_thres):
    # find windows with at least `window_thres` frames in continuous contact
    windows = np.array(find_windows(dist, dist_idx, vo[0], contact_thres, window_thres))
    return windows


def compute_mdev(windows, pred_vh, pred_vo, frame_valid):
    mdev_list = []
    for window in windows:
        m, n, i, j = window
        # extract hand object locations according to pairs
        pred_stable_vh = pred_vh[m : n + 1, i]
        pred_stable_vo = pred_vo[m : n + 1, j]

        # direction of hand and object vertices in time
        pred_delta_vh = pred_stable_vh[1:] - pred_stable_vh[:-1]
        pred_delta_vo = pred_stable_vo[1:] - pred_stable_vo[:-1]

        # difference between hand and object directions
        pred_diff_delta = pred_delta_vh - pred_delta_vo

        # a diff is valid if two consecutive frames are valid
        valid = frame_valid[m : n + 1].clone()
        diff_valid = valid[1:] * valid[:-1]
        diff_valid = diff_valid.bool()

        # set invalid diff to nan
        pred_diff_delta[~diff_valid, :] = float("nan")

        mdev = torch.norm(pred_diff_delta, dim=1)

        # normalize by (valid) window size
        mdev = torch_utils.nanmean(mdev, dim=0)
        mdev_list.append(mdev)
    return mdev_list

def _window_correct_mask(windows, cls_correct_mask, mode="all"):
    """
    Convert a framewise class-correct mask into a windowwise mask.

    Args:
        windows: iterable of windows, where each window has [start, end, ...]
        cls_correct_mask: np.ndarray or tensor of shape (N,)
        mode:
            "all"      -> window is correct only if all frames are correct
            "center"   -> only check the center frame
            "majority" -> >50% of frames are correct

    Returns:
        np.ndarray of shape (num_windows,) with dtype=bool
    """
    if torch.is_tensor(cls_correct_mask):
        cls_correct_mask = cls_correct_mask.detach().cpu().numpy()
    cls_correct_mask = np.asarray(cls_correct_mask).astype(bool).reshape(-1)

    out = []
    for w in windows:
        start = int(w[0])
        end = int(w[1])

        # inclusive range
        win_mask = cls_correct_mask[start:end + 1]

        if len(win_mask) == 0:
            ok = False
        elif mode == "all":
            ok = bool(win_mask.all())
        elif mode == "center":
            ok = bool(win_mask[len(win_mask) // 2])
        elif mode == "majority":
            ok = bool(win_mask.mean() > 0.5)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        out.append(ok)

    return np.asarray(out, dtype=bool)

def eval_motion_deviation(pred, targets, meta_info):
    num_frames, num_verts = pred["mano.v3d.cam.r"].shape[:2]

    is_valid = targets["is_valid"]
    r_valid = targets["right_valid"] * is_valid
    l_valid = targets["left_valid"] * is_valid

    # framewise object-class correctness. Models without a classifier head
    # (e.g. arctic_sf) have no "object.class_logits"; in that case leave the
    # mask all-False so the _cls variant is all-NaN, while mdev/h (computed
    # over all samples below) is unaffected.
    if "object.class_logits" in pred:
        cls_correct_mask = (
            pred["object.class_logits"].argmax(dim=-1).view(-1)
            == targets["obj_class"].view(-1)
        )
        cls_correct_mask = cls_correct_mask & is_valid.bool().view(-1)
        cls_correct_mask = cls_correct_mask.detach().cpu().numpy()
    else:
        cls_correct_mask = np.zeros(is_valid.view(-1).shape[0], dtype=bool)

    # parameters
    contact_thres = 3e-3
    window_thres = 15  # half a second

    # right hand windows
    windows_r = find_windows_wrapper(
        targets["dist.ro"],
        targets["idx.ro"],
        targets["object.v.cam"],
        contact_thres,
        window_thres,
    )

    # left hand windows
    windows_l = find_windows_wrapper(
        targets["dist.lo"],
        targets["idx.lo"],
        targets["object.v.cam"],
        contact_thres,
        window_thres,
    )

    # original mdev values
    mdev_list_r = compute_mdev(
        windows_r, pred["mano.v3d.cam.r"], pred["object.v.cam"], r_valid
    )
    if len(mdev_list_r) > 0:
        mdev_r = torch.stack(mdev_list_r).float()
    else:
        mdev_r = torch.empty(
            (0,),
            device=pred["object.v.cam"].device,
            dtype=pred["object.v.cam"].dtype,
        )

    mdev_list_l = compute_mdev(
        windows_l, pred["mano.v3d.cam.l"], pred["object.v.cam"], l_valid
    )
    if len(mdev_list_l) > 0:
        mdev_l = torch.stack(mdev_list_l).float()
    else:
        mdev_l = torch.empty(
            (0,),
            device=pred["object.v.cam"].device,
            dtype=pred["object.v.cam"].dtype,
        )

    # filtered copies for class-correct windows only
    mdev_r_cls = mdev_r.clone()
    mdev_l_cls = mdev_l.clone()

    if len(mdev_r_cls) > 0:
        mask_r = _window_correct_mask(windows_r, cls_correct_mask, mode="all")
        if len(mask_r) != len(mdev_r_cls):
            raise ValueError(
                f"Right-hand window/mdev mismatch: len(mask_r)={len(mask_r)} "
                f"len(mdev_r)={len(mdev_r_cls)}"
            )
        mask_r = torch.as_tensor(mask_r, device=mdev_r_cls.device, dtype=torch.bool)
        mdev_r_cls[~mask_r] = float("nan")

    if len(mdev_l_cls) > 0:
        mask_l = _window_correct_mask(windows_l, cls_correct_mask, mode="all")
        if len(mask_l) != len(mdev_l_cls):
            raise ValueError(
                f"Left-hand window/mdev mismatch: len(mask_l)={len(mask_l)} "
                f"len(mdev_l)={len(mdev_l_cls)}"
            )
        mask_l = torch.as_tensor(mask_l, device=mdev_l_cls.device, dtype=torch.bool)
        mdev_l_cls[~mask_l] = float("nan")

    # concatenate hands
    mdev_h = torch.cat((mdev_r, mdev_l), dim=0)
    mdev_cls_h = torch.cat((mdev_r_cls, mdev_l_cls), dim=0)

    metric_dict = xdict()
    metric_dict["mdev/h"] = mdev_h
    metric_dict["mdev_cls/h"] = mdev_cls_h
    metric_dict = metric_dict.mul(1000).to_np()  # mm

    return metric_dict


def _choose_fixed_object_patch(hand_pt_m, obj_verts_m, K=4, eps=1e-8):
    """
    hand_pt_m:   [3]
    obj_verts_m: [V, 3]
    Returns:
      idx_k: [K] long
      w_k:   [K] float, sums to 1
    """
    # squared distances [V]
    d2 = ((obj_verts_m - hand_pt_m[None, :]) ** 2).sum(dim=-1)

    if K == 1:
        idx = torch.argmin(d2)
        idx_k = idx.view(1)
        w_k = torch.ones((1,), device=obj_verts_m.device, dtype=obj_verts_m.dtype)
        return idx_k, w_k

    d2_k, idx_k = torch.topk(d2, k=K, largest=False)  # [K], [K]
    w_k = 1.0 / (torch.sqrt(d2_k) + eps)              # inverse distance
    w_k = w_k / (w_k.sum() + eps)
    return idx_k, w_k


def _track_fixed_object_patch(pred_vo_seg, idx_k, w_k):
    """
    pred_vo_seg: [L, V, 3]
    idx_k:       [K]
    w_k:         [K]
    Returns:
      obj_pts: [L, 3] tracked patch point over time
    """
    # [L, K, 3]
    pts_k = pred_vo_seg[:, idx_k, :]
    # weighted sum -> [L, 3]
    obj_pts = (pts_k * w_k[None, :, None]).sum(dim=1)
    return obj_pts


def compute_mdev_sym(windows, pred_vh, pred_vo, frame_valid, knn_k=4):
    """
    Symmetry-robust + slip-sensitive motion deviation.

    - windows are mined from GT (hand vertex + time interval)
    - ignore GT object vertex id j
    - choose a fixed predicted-object patch at frame m via KNN to predicted hand vertex
    - track that same patch via fixed indices/weights across the window
    - compute || (Δhand - Δobj_patch) || averaged over valid transitions
    """
    mdev_list = []
    if windows is None or len(windows) == 0:
        return mdev_list

    for window in windows:
        m, n, i, _ = window  # ignore j
        hand_seg = pred_vh[m:n+1, i]      # [L, 3]
        obj_seg  = pred_vo[m:n+1]         # [L, V, 3]
        L = hand_seg.shape[0]
        if L < 2:
            continue

        # Choose fixed object patch ONCE at start frame m
        idx_k, w_k = _choose_fixed_object_patch(hand_seg[0], obj_seg[0], K=knn_k)

        # Track same patch through time (fixed indices/weights)
        obj_pts = _track_fixed_object_patch(obj_seg, idx_k, w_k)  # [L, 3]

        # Deltas
        dh = hand_seg[1:] - hand_seg[:-1]  # [L-1, 3]
        do = obj_pts[1:] - obj_pts[:-1]    # [L-1, 3]
        diff = dh - do                     # [L-1, 3]

        # Valid transition requires two consecutive valid frames
        valid = frame_valid[m:n+1].clone().bool()
        diff_valid = valid[1:] & valid[:-1]
        diff[~diff_valid] = float("nan")

        # Per-window scalar
        mdev = torch.norm(diff, dim=1)                 # [L-1]
        mdev = torch_utils.nanmean(mdev, dim=0)        # scalar
        mdev_list.append(mdev)

    return mdev_list


# def eval_motion_deviation_sym(pred, targets, meta_info, knn_k=4):
#     is_valid = targets["is_valid"]
#     r_valid = targets["right_valid"] * is_valid
#     l_valid = targets["left_valid"] * is_valid

#     contact_thres = 3e-3
#     window_thres = 15

#     windows_r = find_windows_wrapper(
#         targets["dist.ro"], targets["idx.ro"], targets["object.v.cam"],
#         contact_thres, window_thres
#     )
#     windows_l = find_windows_wrapper(
#         targets["dist.lo"], targets["idx.lo"], targets["object.v.cam"],
#         contact_thres, window_thres
#     )

#     mdev_list_r = compute_mdev_sym(
#         windows_r, pred["mano.v3d.cam.r"], pred["object.v.cam"], r_valid, knn_k=knn_k
#     )
#     mdev_list_l = compute_mdev_sym(
#         windows_l, pred["mano.v3d.cam.l"], pred["object.v.cam"], l_valid, knn_k=knn_k
#     )

#     device = pred["object.v.cam"].device
#     mdev_r = torch.stack(mdev_list_r) if len(mdev_list_r) else torch.empty((0,), device=device)
#     mdev_l = torch.stack(mdev_list_l) if len(mdev_list_l) else torch.empty((0,), device=device)
#     mdev_h = torch.cat((mdev_r, mdev_l), dim=0)

#     metric_dict = xdict()
#     metric_dict["mdev_sym/h"] = mdev_h
#     metric_dict = metric_dict.mul(1000).to_np()  # mm
#     return metric_dict

def eval_motion_deviation_sym(pred, targets, meta_info):
    num_frames, num_verts = pred["mano.v3d.cam.r"].shape[:2]

    is_valid = targets["is_valid"]
    r_valid = targets["right_valid"] * is_valid
    l_valid = targets["left_valid"] * is_valid

    # framewise object-class correctness. Models without a classifier head
    # (e.g. arctic_sf) have no "object.class_logits"; in that case leave the
    # mask all-False so the _cls variant is all-NaN, while mdev/h (computed
    # over all samples below) is unaffected.
    if "object.class_logits" in pred:
        cls_correct_mask = (
            pred["object.class_logits"].argmax(dim=-1).view(-1)
            == targets["obj_class"].view(-1)
        )
        cls_correct_mask = cls_correct_mask & is_valid.bool().view(-1)
        cls_correct_mask = cls_correct_mask.detach().cpu().numpy()
    else:
        cls_correct_mask = np.zeros(is_valid.view(-1).shape[0], dtype=bool)

    # parameters
    contact_thres = 3e-3
    window_thres = 15  # half a second

    # right hand windows
    windows_r = find_windows_wrapper(
        targets["dist.ro"],
        targets["idx.ro"],
        targets["object.v.cam"],
        contact_thres,
        window_thres,
    )

    # left hand windows
    windows_l = find_windows_wrapper(
        targets["dist.lo"],
        targets["idx.lo"],
        targets["object.v.cam"],
        contact_thres,
        window_thres,
    )

    # original symmetric mdev values
    mdev_list_r = compute_mdev_sym(
        windows_r, pred["mano.v3d.cam.r"], pred["object.v.cam"], r_valid
    )
    if len(mdev_list_r) > 0:
        mdev_r = torch.stack(mdev_list_r).float()
    else:
        mdev_r = torch.empty(
            (0,),
            device=pred["object.v.cam"].device,
            dtype=pred["object.v.cam"].dtype,
        )

    mdev_list_l = compute_mdev_sym(
        windows_l, pred["mano.v3d.cam.l"], pred["object.v.cam"], l_valid
    )
    if len(mdev_list_l) > 0:
        mdev_l = torch.stack(mdev_list_l).float()
    else:
        mdev_l = torch.empty(
            (0,),
            device=pred["object.v.cam"].device,
            dtype=pred["object.v.cam"].dtype,
        )

    # filtered copies for class-correct windows only
    mdev_r_cls = mdev_r.clone()
    mdev_l_cls = mdev_l.clone()

    if len(mdev_r_cls) > 0:
        mask_r = _window_correct_mask(windows_r, cls_correct_mask, mode="all")
        if len(mask_r) != len(mdev_r_cls):
            raise ValueError(
                f"Right-hand sym window/mdev mismatch: len(mask_r)={len(mask_r)} "
                f"len(mdev_r)={len(mdev_r_cls)}"
            )
        mask_r = torch.as_tensor(mask_r, device=mdev_r_cls.device, dtype=torch.bool)
        mdev_r_cls[~mask_r] = float("nan")

    if len(mdev_l_cls) > 0:
        mask_l = _window_correct_mask(windows_l, cls_correct_mask, mode="all")
        if len(mask_l) != len(mdev_l_cls):
            raise ValueError(
                f"Left-hand sym window/mdev mismatch: len(mask_l)={len(mask_l)} "
                f"len(mdev_l)={len(mdev_l_cls)}"
            )
        mask_l = torch.as_tensor(mask_l, device=mdev_l_cls.device, dtype=torch.bool)
        mdev_l_cls[~mask_l] = float("nan")

    # concatenate hands
    mdev_sym_h = torch.cat((mdev_r, mdev_l), dim=0)
    mdev_sym_cls_h = torch.cat((mdev_r_cls, mdev_l_cls), dim=0)

    metric_dict = xdict()
    metric_dict["mdev_sym/h"] = mdev_sym_h
    metric_dict["mdev_sym_cls/h"] = mdev_sym_cls_h
    metric_dict = metric_dict.mul(1000).to_np()  # mm

    return metric_dict
