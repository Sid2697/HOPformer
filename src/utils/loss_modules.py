import torch
import torch.nn as nn

from torch import Tensor
import common.torch_utils as torch_utils
from common.torch_utils import nanmean

l1_loss = nn.L1Loss(reduction="none")
mse_loss = nn.MSELoss(reduction="none")


# Code taken from: https://github.com/airalcorn2/pytorch-geodesic-loss/blob/master/geodesic_loss.py
class GeodesicLoss(nn.Module):
    def __init__(self, eps: float = 1e-7, reduction: str = "mean") -> None:
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(
        self,
        input: Tensor,
        target: Tensor,
        is_valid: Tensor | float | int | bool | None = None,
    ) -> Tensor:
        # Save batch/joint shape for validity handling
        orig_shape = input.shape[:-2]  # () / (N,) / (B,J)

        # Flatten rotations to (M, 3, 3)
        input = input.reshape(-1, 3, 3)
        target = target.reshape(-1, 3, 3)
        M = input.shape[0]

        # -----------------------------
        # Handle validity mask
        # -----------------------------
        if is_valid is not None:
            # Convert scalars / lists / tensors -> tensor on correct device
            is_valid = torch.as_tensor(is_valid, device=input.device)

            # Scalar validity: apply to all
            if is_valid.numel() == 1:
                valid_all = bool(is_valid.item())
                if not valid_all:
                    # No valid elements: return safe zero (avoid nan)
                    if self.reduction == "none":
                        return input.new_zeros((0,))
                    return input.new_zeros(())
                # valid_all == True -> no masking needed
                is_valid = None
            else:
                # Non-scalar validity: reshape/broadcast to match flattened M
                if len(orig_shape) == 2:
                    B, J = orig_shape

                    # is_valid can be (B,J) or (B,)
                    if is_valid.shape == (B, J):
                        is_valid = is_valid.reshape(-1)
                    elif is_valid.shape == (B,):
                        # broadcast per-sample validity across joints
                        is_valid = is_valid[:, None].expand(B, J).reshape(-1)
                    elif is_valid.numel() == M:
                        is_valid = is_valid.reshape(-1)
                    else:
                        raise ValueError(
                            f"is_valid has shape {tuple(is_valid.shape)}; expected (B,J)={B,J}, (B,)={(B,)}, or numel()=={M}"
                        )
                else:
                    # (N,3,3) case
                    if is_valid.numel() != M:
                        raise ValueError(
                            f"is_valid numel {is_valid.numel()} does not match number of matrices {M}"
                        )
                    is_valid = is_valid.reshape(-1)

                is_valid = is_valid.bool()
                input = input[is_valid]
                target = target[is_valid]

        # -----------------------------
        # Geodesic distance on SO(3)
        # -----------------------------
        if input.numel() == 0:
            # Mask removed everything: return safe zero
            if self.reduction == "none":
                return input.new_zeros((0,))
            return input.new_zeros(())

        R_diffs = input @ target.transpose(-1, -2)
        traces = R_diffs.diagonal(dim1=-2, dim2=-1).sum(-1)

        cos_theta = (traces - 1) / 2
        cos_theta = torch.clamp(cos_theta, -1 + self.eps, 1 - self.eps)
        dists = torch.acos(cos_theta)  # radians

        # -----------------------------
        # Reduction
        # -----------------------------
        if self.reduction == "none":
            return dists
        elif self.reduction == "mean":
            return dists.mean()
        elif self.reduction == "sum":
            return dists.sum()
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}")



def subtract_root_batch(joints: torch.Tensor, root_idx: int):
    assert len(joints.shape) == 3
    assert joints.shape[2] == 3
    joints_ra = joints.clone()
    root = joints_ra[:, root_idx : root_idx + 1].clone()
    joints_ra = joints_ra - root
    return joints_ra


def compute_contact_devi_loss(pred, targets):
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
    cd_ro = nanmean(cd_ro)
    cd_lo = nanmean(cd_lo)
    cd_ro = torch.nan_to_num(cd_ro)
    cd_lo = torch.nan_to_num(cd_lo)
    return cd_ro, cd_lo


def contact_deviation(pred_v3d_o, pred_v3d_r, dist_ro, idx_ro, is_valid, _right_valid):
    right_valid = _right_valid.clone() * is_valid
    contact_dist = 3 * 1e-3  # 3mm considered in contact
    vo_r_corres = torch.gather(pred_v3d_o, 1, idx_ro[:, :, None].repeat(1, 1, 3))

    # displacement vector H->O
    disp_ro = vo_r_corres - pred_v3d_r  # batch, num_v, 3
    invalid_ridx = (1 - right_valid).nonzero()[:, 0]
    disp_ro[invalid_ridx] = float("nan")
    disp_ro[dist_ro > contact_dist] = float("nan")
    cd = (disp_ro**2).sum(dim=2).sqrt()
    err_ro = torch_utils.nanmean(cd, axis=1)  # .cpu().numpy()  # m
    return err_ro


def keypoint_3d_loss(pred_keypoints_3d, gt_keypoints_3d, criterion, jts_valid):
    """
    Compute 3D keypoint loss for the examples that 3D keypoint annotations are available.
    The loss is weighted by the confidence.
    """

    gt_root = gt_keypoints_3d[:, :1, :]
    gt_keypoints_3d = gt_keypoints_3d - gt_root
    pred_root = pred_keypoints_3d[:, :1, :]
    pred_keypoints_3d = pred_keypoints_3d - pred_root

    return joints_loss(pred_keypoints_3d, gt_keypoints_3d, criterion, jts_valid)


def object_kp3d_loss(pred_3d, gt_3d, criterion, is_valid):
    num_kps = pred_3d.shape[1] // 2
    pred_3d_ra = subtract_root_batch(pred_3d, root_idx=num_kps)
    gt_3d_ra = subtract_root_batch(gt_3d, root_idx=num_kps)
    loss_kp = vector_loss(
        pred_3d_ra,
        gt_3d_ra,
        criterion=criterion,
        is_valid=is_valid,
    )
    return loss_kp


def hand_kp3d_loss(pred_3d, gt_3d, criterion, jts_valid):
    pred_3d_ra = subtract_root_batch(pred_3d, root_idx=0)
    gt_3d_ra = subtract_root_batch(gt_3d, root_idx=0)
    loss_kp = keypoint_3d_loss(
        pred_3d_ra, gt_3d_ra, criterion=criterion, jts_valid=jts_valid
    )
    return loss_kp


def vector_loss(pred_vector, gt_vector, criterion, is_valid=None):
    dist = criterion(pred_vector, gt_vector)
    if is_valid is not None:
        if is_valid.sum() == 0:
            return torch.zeros((1)).to(gt_vector.device)
        valid_idx = is_valid.long().bool()
        dist = dist[valid_idx]
    loss = dist.mean().view(-1)
    return loss


def joints_loss(pred_vector, gt_vector, criterion, jts_valid):
    dist = criterion(pred_vector, gt_vector)
    if jts_valid is not None:
        dist = dist * jts_valid[:, :, None]
    loss = dist.mean().view(-1)
    return loss


def mano_loss(pred_rotmat, pred_betas, gt_rotmat, gt_betas, criterion, is_valid=None):
    loss_regr_pose = vector_loss(pred_rotmat, gt_rotmat, criterion, is_valid)
    loss_regr_betas = vector_loss(pred_betas, gt_betas, criterion, is_valid)
    return loss_regr_pose, loss_regr_betas

def obj_loss(obj_logits, gt_labels, criterion, is_valid=None):
    if is_valid is not None:
        if is_valid.sum() == 0:
            return torch.zeros((1)).to(gt_labels.device)
        valid_idx = is_valid.long().bool()
        obj_logits = obj_logits[valid_idx]
        gt_labels = gt_labels[valid_idx]
    loss = criterion(obj_logits, gt_labels)
    return loss
