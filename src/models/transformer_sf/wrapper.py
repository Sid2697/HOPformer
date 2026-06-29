from src.callbacks.loss.loss_transformer_sf import compute_loss
from src.callbacks.process.process_arctic import process_data as process_data_arctic
from src.callbacks.process.process_epic import process_data as process_data_epic
from src.callbacks.vis.visualize_arctic import visualize_all
from src.models.generic.wrapper import GenericWrapper
from src.models.transformer_sf.model import TransformerSF


class TransformerSFWrapper(GenericWrapper):
    def __init__(self, args):
        super().__init__(args)
        self.model = TransformerSF(
            backbone=args.backbone,
            focal_length=args.focal_length,
            img_res=args.img_res,
            args=args,
        )
        if args.dataset == 'arctic':
            self.process_fn = process_data_arctic
        else:
            self.process_fn = process_data_epic
        self.loss_fn = compute_loss
        self.metric_dict = [
            "cdev",
            "mrrpe",
            "mpjpe.ra",
            "aae",
            "success_rate",
            "adds",
            "cdev_sym",
            "mdev_sym",
            "mdev",
            "acc_err_pose",
        ]
        if args.dataset == 'epic':
            self.metric_dict.remove("aae")  # aae is ARCTIC-only (articulation)

        self.vis_fns = [visualize_all]

        self.num_vis_train = 1
        self.num_vis_val = 1

    def inference(self, inputs, meta_info):
        return super().inference_pose(inputs, meta_info)
