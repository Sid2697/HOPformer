import torch
import torch.nn as nn
from common.rot import axis_angle_to_matrix

from src.utils.loss_modules import (
    compute_contact_devi_loss,
    hand_kp3d_loss,
    joints_loss,
    object_kp3d_loss,
    vector_loss,
    GeodesicLoss,
    obj_loss,
    mano_loss,
)

l1_loss = nn.L1Loss(reduction="none")
mse_loss = nn.MSELoss(reduction="none")
cross_entropy_loss = nn.CrossEntropyLoss()
geodesic_loss = GeodesicLoss()


def compute_loss(pred, gt, meta_info, args):
    # unpacking pred and gt
    pred_betas_r = pred["mano.beta.r"]
    pred_rotmat_r = pred["mano.pose.r"]
    pred_joints_r = pred["mano.j3d.cam.r"]
    pred_projected_keypoints_2d_r = pred["mano.j2d.norm.r"]
    pred_betas_l = pred["mano.beta.l"]
    pred_rotmat_l = pred["mano.pose.l"]
    pred_joints_l = pred["mano.j3d.cam.l"]
    pred_projected_keypoints_2d_l = pred["mano.j2d.norm.l"]
    pred_kp2d_o = pred["object.kp2d.norm"]
    pred_kp3d_o = pred["object.kp3d.cam"]
    pred_rot = pred["object.rot"].view(-1, 9).float()
    pred_radian = pred["object.radian"].view(-1).float()

    gt_pose_r = gt["mano.pose.r"]
    gt_betas_r = gt["mano.beta.r"]
    gt_joints_r = gt["mano.j3d.cam.r"]
    gt_keypoints_2d_r = gt["mano.j2d.norm.r"]
    gt_pose_l = gt["mano.pose.l"]
    gt_betas_l = gt["mano.beta.l"]
    gt_joints_l = gt["mano.j3d.cam.l"]
    gt_keypoints_2d_l = gt["mano.j2d.norm.l"]
    if args.dataset == 'epic':
        # Coz we don't have articulated object in EPIC
        gt_kp2d_o = gt["object.kp2d.norm"]
    elif args.dataset == 'arctic':
        gt_kp2d_o = torch.cat((gt["object.kp2d.norm.t"], gt["object.kp2d.norm.b"]), dim=1)
    else:
        raise NotImplementedError(f'Dataset {args.dataset} not supported for loss computation')
    gt_kp3d_o = gt["object.kp3d.cam"]
    gt_rot = gt["object.rot"].view(-1, 9).float()
    gt_radian = gt["object.radian"].view(-1).float()

    is_valid = gt["is_valid"]
    right_valid = gt["right_valid"]
    left_valid = gt["left_valid"]
    joints_valid_r = gt["joints_valid_r"]
    joints_valid_l = gt["joints_valid_l"]

    # reshape
    gt_pose_r = axis_angle_to_matrix(gt_pose_r.reshape(-1, 3)).reshape(-1, 16, 3, 3)
    gt_pose_l = axis_angle_to_matrix(gt_pose_l.reshape(-1, 3)).reshape(-1, 16, 3, 3)

    # use geodesic loss for MANO pose vector
    loss_regr_pose_r, loss_regr_betas_r = mano_loss(
        pred_rotmat_r,
        pred_betas_r,
        gt_pose_r,
        gt_betas_r,
        criterion=mse_loss,
        is_valid=right_valid,
    )
    loss_regr_pose_l, loss_regr_betas_l = mano_loss(
        pred_rotmat_l,
        pred_betas_l,
        gt_pose_l,
        gt_betas_l,
        criterion=mse_loss,
        is_valid=left_valid,
    )

    # Compute 2D reprojection loss for the keypoints
    loss_keypoints_r = joints_loss(
        pred_projected_keypoints_2d_r,
        gt_keypoints_2d_r,
        criterion=mse_loss,
        jts_valid=joints_valid_r,
    )
    loss_keypoints_l = joints_loss(
        pred_projected_keypoints_2d_l,
        gt_keypoints_2d_l,
        criterion=mse_loss,
        jts_valid=joints_valid_l,
    )

    loss_keypoints_o = vector_loss(
        pred_kp2d_o, gt_kp2d_o, criterion=mse_loss, is_valid=is_valid
    )

    # Compute 3D keypoint loss
    loss_keypoints_3d_r = hand_kp3d_loss(
        pred_joints_r, gt_joints_r, mse_loss, joints_valid_r
    )
    loss_keypoints_3d_l = hand_kp3d_loss(
        pred_joints_l, gt_joints_l, mse_loss, joints_valid_l
    )
    loss_keypoints_3d_o = object_kp3d_loss(pred_kp3d_o, gt_kp3d_o, mse_loss, is_valid)

    if args.dataset == 'arctic':
        # Only ARCTIC has articulated object
        loss_radian = vector_loss(pred_radian, gt_radian, mse_loss, is_valid)
    loss_rot = geodesic_loss(pred_rot.view(-1, 3, 3), gt_rot.view(-1, 3, 3), is_valid)
    loss_transl_l = vector_loss(
        pred["mano.cam_t.wp.l"] - pred["mano.cam_t.wp.r"],
        gt["mano.cam_t.wp.l"] - gt["mano.cam_t.wp.r"],
        mse_loss,
        right_valid * left_valid,
    )
    loss_transl_o = vector_loss(
        pred["object.cam_t.wp"] - pred["mano.cam_t.wp.r"],
        gt["object.cam_t.wp"] - gt["mano.cam_t.wp.r"],
        mse_loss,
        right_valid * is_valid,
    )

    loss_cam_t_r = vector_loss(
        pred["mano.cam_t.wp.r"],
        gt["mano.cam_t.wp.r"],
        mse_loss,
        right_valid,
    )
    loss_cam_t_l = vector_loss(
        pred["mano.cam_t.wp.l"],
        gt["mano.cam_t.wp.l"],
        mse_loss,
        left_valid,
    )
    loss_cam_t_o = vector_loss(
        pred["object.cam_t.wp"], gt["object.cam_t.wp"], mse_loss, is_valid
    )

    obj_loss_value = obj_loss(
        pred['object.class_logits'], 
        gt['obj_class'].long(),
        criterion=cross_entropy_loss,
        is_valid=is_valid,
    )


    cd_ro, cd_lo = compute_contact_devi_loss(pred, gt)
    loss_dict = {
        "loss/mano/cam_t/r": (loss_cam_t_r, args.w_mano_cam_t_r),
        "loss/mano/cam_t/l": (loss_cam_t_l, args.w_mano_cam_t_l),
        "loss/object/cam_t": (loss_cam_t_o, args.w_obj_cam_t),
        "loss/mano/kp2d/r": (loss_keypoints_r, args.w_mano_kp2d_r),
        "loss/mano/kp3d/r": (loss_keypoints_3d_r, args.w_mano_kp3d_r),
        "loss/mano/pose/r": (loss_regr_pose_r, args.w_mano_pose_r),
        "loss/mano/beta/r": (loss_regr_betas_r, args.w_mano_beta_r),
        "loss/mano/kp2d/l": (loss_keypoints_l, args.w_mano_kp2d_l),
        "loss/mano/kp3d/l": (loss_keypoints_3d_l, args.w_mano_kp3d_l),
        "loss/mano/pose/l": (loss_regr_pose_l, args.w_mano_pose_l),
        "loss/cd": (cd_ro + cd_lo, args.w_cd),
        "loss/mano/transl/l": (loss_transl_l, args.w_mano_transl_l),
        "loss/mano/beta/l": (loss_regr_betas_l, args.w_mano_beta_l),
        "loss/object/kp2d": (loss_keypoints_o, args.w_obj_kp2d),
        "loss/object/kp3d": (loss_keypoints_3d_o, args.w_obj_kp3d),
        "loss/object/rot": (loss_rot, args.w_obj_rot),
        "loss/object/transl": (loss_transl_o, args.w_obj_transl),
        "loss/object/class": (obj_loss_value, args.w_obj_class),
    }
    if args.dataset == 'arctic':
        loss_dict["loss/object/radian"] = (loss_radian, args.w_obj_radian)
    if hasattr(args, "active_losses"):
        loss_dict = {k: v for k, v in loss_dict.items() if k in args.active_losses}
    return loss_dict
