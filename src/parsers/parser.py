import argparse

from easydict import EasyDict

from common.args_utils import set_default_params
from src.parsers.generic_parser import add_generic_args

ALL_LOSSES = [
    "loss/mano/cam_t/r",
    "loss/mano/kp2d/r",
    "loss/mano/kp3d/r",
    "loss/mano/pose/r",
    "loss/mano/beta/r",
    "loss/mano/cam_t/l",
    "loss/mano/kp2d/l",
    "loss/mano/kp3d/l",
    "loss/mano/pose/l",
    "loss/mano/beta/l",
    "loss/mano/transl/l",
    "loss/object/cam_t",
    "loss/object/kp2d",
    "loss/object/kp3d",
    "loss/object/rot",
    "loss/object/transl",
    "loss/object/radian",
    "loss/object/class",
    "loss/cd",
]


def construct_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        choices=[
            None,
            "arctic_sf",
            "transformer_sf",
        ],
    )
    parser.add_argument("--precision", type=str, default="16")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--exp_key", type=str, default=None)
    parser.add_argument("--save_eval_imgs", action="store_true")
    parser.add_argument("--extraction_mode", type=str, default=None)
    parser.add_argument("--img_feat_version", type=str, default=None)
    # Train/eval the model without articulation
    parser.add_argument("--without_arti", action="store_true")
    parser.add_argument("--window_size", type=int, default=None)
    parser.add_argument("--window_dilation", type=int, default=None)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--queries", type=str, default="per_joint")
    parser.add_argument("--decoder_dim", type=int, default=512)
    parser.add_argument("--decoder_depth", type=int, default=6)
    parser.add_argument("--temporal_fusion", type=str, default="conv")
    parser.add_argument("--wilor_default_dir", type=str, default='./pretrained_models/wilor', help="Directory holding WiLoR's wilor_final.ckpt + model_config.yaml. See README §'WiLoR hand features' for how to download them.")
    parser.add_argument("--view_filter", default=-1, help="Filter the view for saving validation images", type=int)
    parser.add_argument("--dataset", type=str, default='arctic', choices=['arctic', 'epic'], help="Choose the dataset to use")

    parser.add_argument(
        "--active_losses",
        nargs="+",
        default=ALL_LOSSES,
        help=(
            "List of active loss terms to include during training. "
        ),
    )

    loss_weights = parser.add_argument_group('Loss Weights')
    loss_weights.add_argument("--w_mano_cam_t_r", type=float, default=1.0) # 10
    loss_weights.add_argument("--w_mano_cam_t_l", type=float, default=1.0) # 10
    loss_weights.add_argument("--w_obj_cam_t", type=float, default=1.0) # 10
    loss_weights.add_argument("--w_mano_kp2d_r", type=float, default=5.0)
    loss_weights.add_argument("--w_mano_kp3d_r", type=float, default=5.0)   # 10
    loss_weights.add_argument("--w_mano_pose_r", type=float, default=10.0)
    loss_weights.add_argument("--w_mano_beta_r", type=float, default=0.001)
    loss_weights.add_argument("--w_mano_kp2d_l", type=float, default=5.0)
    loss_weights.add_argument("--w_mano_kp3d_l", type=float, default=10.0)
    loss_weights.add_argument("--w_mano_pose_l", type=float, default=10.0)
    loss_weights.add_argument("--w_cd", type=float, default=1.0)    # 100
    loss_weights.add_argument("--w_mano_transl_l", type=float, default=1.0)
    loss_weights.add_argument("--w_mano_beta_l", type=float, default=0.001)
    loss_weights.add_argument("--w_obj_kp2d", type=float, default=1.0)
    loss_weights.add_argument("--w_obj_kp3d", type=float, default=5.0)  # 10
    loss_weights.add_argument("--w_obj_rot", type=float, default=1.0)
    loss_weights.add_argument("--w_obj_transl", type=float, default=1.0)
    loss_weights.add_argument("--w_obj_class", type=float, default=0.001)
    loss_weights.add_argument("--w_obj_radian", type=float, default=1.0)

    parser = add_generic_args(parser)
    args = EasyDict(vars(parser.parse_args()))

    if args.method in ["arctic_sf"]:
        import src.parsers.configs.arctic_sf as config
    elif args.method in ["transformer_sf"]:
        import src.parsers.configs.transformer_sf as config
    else:
        assert False

    default_args = (
        config.DEFAULT_ARGS_EGO if args.setup in ["p2"] else config.DEFAULT_ARGS_ALLO
    )
    args = set_default_params(args, default_args)

    args.focal_length = 1000.0
    args.img_res = 224
    args.rot_factor = 30.0
    args.noise_factor = 0.4
    args.scale_factor = 0.25
    args.flip_prob = 0.0
    args.img_norm_mean = [0.485, 0.456, 0.406]
    args.img_norm_std = [0.229, 0.224, 0.225]
    args.pin_memory = True
    args.shuffle_train = True
    # args.seed = 1
    args.grad_clip = 150.0
    args.use_gt_k = False  # use weak perspective camera or the actual intrinsics
    args.speedup = True  # load cropped images for faster training
    # args.speedup = False # uncomment this to load full images instead
    args.max_dist = 0.10  # distance range the model predicts on
    args.ego_image_scale = 0.3

    args.project = "arctic"
    args.interface_p = None

    if args.fast_dev_run:
        args.num_workers = 0
        args.batch_size = 8
        args.trainsplit = "minitrain"
        args.valsplit = "minival"
        args.log_every = 5
        args.window_size = 3

    return args

# --w_mano_cam_t_r 10.0 --w_mano_cam_t_l 10.0 --w_obj_cam_t 10.0 --w_mano_kp2d_r 5.0 --w_mano_kp3d_r 10.0 --w_mano_pose_r 10.0 --w_mano_beta_r 0.001 --w_mano_kp2d_l 5.0 --w_mano_kp3d_l 10.0 --w_mano_pose_l 10.0 --w_cd 100.0 --w_mano_transl_l 1.0 --w_mano_beta_l 0.001 --w_obj_kp2d 1.0 --w_obj_kp3d 10.0 --w_obj_rot 1.0 --w_obj_transl 1.0 --w_obj_class 0.001 --w_obj_radian 1.0