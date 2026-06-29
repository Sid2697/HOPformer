import os

import torch
import torch.nn as nn

from src.models import wilor
# from src.models.wilor.datasets.utils import fliplr_params_pytorch
import common.ld_utils as ld_utils
from common.xdict import xdict
from src.nets.backbone.resnet import resnet50, resnet101, resnet152
from src.nets.backbone.swin import Swin
from src.nets.backbone.vit import ViT
from src.nets.obj_heads.obj_classifier import ObjClassifier
from src.nets.hand_heads.hand_transformer import HandTransformer
from src.nets.hand_heads.mano_head import MANOHead
from src.nets.obj_heads.obj_head import ArtiHead


class TransformerSF(nn.Module):
    def __init__(self, backbone: str, focal_length: float, img_res: int, args):
        super().__init__()
        self.args = args
        # backbone output needs to be (B, C, H, W)
        match backbone:
            case "resnet50":
                self.backbone = resnet50(pretrained=True)
                self.feature_dim = 2048
                self.num_tokens = None # TODO
                num_feature_pos_enc = 49
            case "resnet101":
                self.backbone = resnet101(pretrained=True)
                self.feature_dim = 2048
                self.num_tokens = None # TODO
                num_feature_pos_enc = 49
            case "resnet152":
                self.backbone = resnet152(pretrained=True)
                self.feature_dim = 2048
                self.num_tokens = None # TODO
                num_feature_pos_enc = 49
            case "vit-s":
                self.backbone = ViT("dinov2_vits14")
                self.feature_dim = 384
                self.num_tokens = None # TODO
                num_feature_pos_enc = None
            case "vit-b":
                self.backbone = ViT("dinov2_vitb14")
                self.feature_dim = 768
                self.num_tokens = None # TODO
                num_feature_pos_enc = None
            case "vit-l":
                self.backbone = ViT("dinov2_vitl14")
                self.feature_dim = 1024
                self.num_tokens = None # TODO
                num_feature_pos_enc = None
            case "vit-g":
                self.backbone = ViT("dinov2_vitg14")
                self.feature_dim = 1536
                self.num_tokens = 256
                num_feature_pos_enc = None
            case "swin-t" | "swin-s" | "swin-b" as kind:
                self.backbone = Swin(kind)
                self.feature_dim = 1024 if kind == "swin-b" else 768
                num_feature_pos_enc = 49
                self.num_tokens = None # TODO
            case _:
                assert False
        wilor_ckpt = f"{args.wilor_default_dir}/wilor_final.ckpt"
        wilor_cfg = f"{args.wilor_default_dir}/model_config.yaml"
        for p in (wilor_ckpt, wilor_cfg):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"WiLoR file not found: {p}. Set --wilor_default_dir to the folder holding "
                    f"wilor_final.ckpt + model_config.yaml. See README §'WiLoR hand features' to download them."
                )
        self.hand_backbone, _ = wilor.load_wilor(
            checkpoint_path=wilor_ckpt,
            cfg_path=wilor_cfg,
        )
        self.jwem_projection = nn.Linear(1280, self.feature_dim)

        self.head = HandTransformer(
            feature_dim=self.feature_dim,
            decoder_dim=args.decoder_dim,
            decoder_depth=args.decoder_depth,
            num_feature_pos_enc=num_feature_pos_enc,
            queries=args.queries,
            num_tokens=self.num_tokens,
            args=args,
        )

        if self.args.dataset == 'arctic':
            num_classes = 11
        elif self.args.dataset == 'epic':
            num_classes = 9
        else:
            raise ValueError(f"Unknown dataset {self.args.dataset}")

        self.obj_classifier = ObjClassifier(
            feature_dim=self.feature_dim,
            num_classes=num_classes,
        )

        if args.freeze_backbone:
            self.backbone.requires_grad_(False)

        self.mano_r = MANOHead(
            is_rhand=True, focal_length=focal_length, img_res=img_res
        )

        self.mano_l = MANOHead(
            is_rhand=False, focal_length=focal_length, img_res=img_res
        )

        self.arti_head = ArtiHead(focal_length=focal_length, img_res=img_res, args=args)
        self.mode = "train"
        self.img_res = img_res
        self.focal_length = focal_length

    def forward(self, inputs, meta_info):
        images = inputs["img"]
        B = images.shape[0]
        query_names = meta_info["query_names"]
        K = meta_info["intrinsics"]
        features = self.backbone(images)    # B, 1536, 16, 16
        feat_vec = features.view(features.shape[0], features.shape[1], -1).mean(dim=2)
        batched_imgs = torch.cat([inputs["left_hand"], inputs["right_hand"]], dim=0)
        hand_feats = self.hand_backbone.get_vit_features({"img": batched_imgs})  # (2B, 210, 1280)
        hand_proj = self.jwem_projection(hand_feats)  # (2B, 210, 1536)
        left_hand_proj, right_hand_proj = hand_proj.chunk(2, dim=0)  # Each (B, 210, 1536)
        features = features.view(B, self.feature_dim, -1).permute(0, 2, 1)  # B, 256, 1536
        hand_proj_combined = torch.cat((left_hand_proj, right_hand_proj), dim=1)    # B, 420, 1536
        mano_params_r, mano_params_l, articulation_params = self.head(hand_proj_combined, features)

        mano_output_r = self.mano_r(
            rotmat=mano_params_r.pose,
            shape=mano_params_r.shape,
            K=K,
            cam=mano_params_r.root,
        )

        mano_output_l = self.mano_l(
            rotmat=mano_params_l.pose,
            shape=mano_params_l.shape,
            K=K,
            cam=mano_params_l.root,
        )

        # fwd mesh when in val or vis
        arti_output = self.arti_head(
            rot=articulation_params.rotation,
            angle=articulation_params.angle,
            query_names=query_names,
            cam=articulation_params.root,
            K=K,
            without_arti=self.args.without_arti,
        )

        obj_class_logits = self.obj_classifier(feat_vec.unsqueeze(-1).unsqueeze(-1))
        arti_output["class_logits"] = obj_class_logits

        mano_output_r = ld_utils.prefix_dict(mano_output_r, "mano.")
        mano_output_l = ld_utils.prefix_dict(mano_output_l, "mano.")
        arti_output = ld_utils.prefix_dict(arti_output, "object.")
        output = xdict()
        output.merge(mano_output_r)
        output.merge(mano_output_l)
        output.merge(arti_output)
        output["feat_vec"] = feat_vec.cpu().detach()
        return output
