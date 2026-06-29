import time

import numpy as np
import pytorch_lightning as pl
import torch
import torch.optim as optim
from pytorch_lightning.loggers.wandb import WandbLogger
from tqdm import tqdm

import common.pl_utils as pl_utils
from common.comet_utils import log_dict
from common.comet_utils import push_images as comet_push_images
from common.pl_utils import avg_losses_cpu, push_checkpoint_metric
from common.xdict import xdict


class AbstractPL(pl.LightningModule):
    def __init__(
        self,
        args,
        tracked_metric,
        metric_init_val,
        high_loss_val,
    ):
        super().__init__()
        self.save_hyperparameters(
            {k: v for k, v in args.items() if k not in ["experiment", "gpu"]}
        )
        self.experiment = args.experiment
        self.args = args
        self.tracked_metric = tracked_metric
        self.metric_init_val = metric_init_val

        self.started_training = False
        self.loss_dict_vec = []
        self.vis_train_batches = []
        self.vis_val_batches = []
        self.high_loss_val = high_loss_val
        self.max_vis_examples = 2
        self.val_step_outputs = []
        self.test_step_outputs = []

    def set_training_flags(self):
        self.started_training = True

    def _sanitize_state_dict_for_obj_classifier(self, state_dict, checkpoint=None):
        current_state_dict = self.state_dict()
        ckpt_dataset = None
        if checkpoint is not None:
            ckpt_dataset = checkpoint.get("hyper_parameters", {}).get("dataset")

        keep_state_dict = {}
        removed_keys = []
        for key, value in state_dict.items():
            if "obj_classifier" in key:
                if ckpt_dataset is not None and ckpt_dataset == self.args.dataset:
                    keep_state_dict[key] = value
                    continue
                if key in current_state_dict and current_state_dict[key].shape == value.shape:
                    keep_state_dict[key] = value
                    continue
                removed_keys.append(key)
                continue
            keep_state_dict[key] = value

        return keep_state_dict, removed_keys

    def load_from_ckpt(self, ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict, removed_keys = self._sanitize_state_dict_for_obj_classifier(
            checkpoint["state_dict"], checkpoint=checkpoint
        )
        if removed_keys:
            print(f"Dropped stale obj_classifier weights: {removed_keys}")
        print(self.load_state_dict(state_dict, strict=False))

    def on_load_checkpoint(self, checkpoint):
        if "state_dict" not in checkpoint:
            return
        state_dict, removed_keys = self._sanitize_state_dict_for_obj_classifier(
            checkpoint["state_dict"], checkpoint=checkpoint
        )
        if removed_keys:
            print(f"Dropped stale obj_classifier weights: {removed_keys}")
        checkpoint["state_dict"] = state_dict

    def training_step(self, batch, batch_idx):
        self.set_training_flags()
        if len(self.vis_train_batches) < self.num_vis_train:
            self.vis_train_batches.append(batch)
        inputs, targets, meta_info = batch

        out = self.forward(inputs, targets, meta_info, "train")
        loss = out["loss"]

        loss = {k: loss[k].mean().view(-1) for k in loss}
        total_loss = sum(loss[k] for k in loss)

        loss_dict = {"total_loss": total_loss, "loss": total_loss}
        loss_dict.update(loss)

        for k, v in loss_dict.items():
            if k != "loss":
                loss_dict[k] = v.detach()

        log_every = self.args.log_every
        self.loss_dict_vec.append(loss_dict)
        self.loss_dict_vec = self.loss_dict_vec[len(self.loss_dict_vec) - log_every :]
        if batch_idx % log_every == 0 and batch_idx != 0:
            running_loss_dict = avg_losses_cpu(self.loss_dict_vec)
            running_loss_dict = xdict(running_loss_dict).postfix("__train")
            log_dict(self.experiment, running_loss_dict, step=self.global_step)
        self.log_dict(xdict(loss_dict).postfix("__train"), on_epoch=True)
        return loss_dict

    def on_train_epoch_end(self):
        self.experiment.log_epoch_end(self.current_epoch)

    def validation_step(self, batch, batch_idx):
        if len(self.vis_val_batches) < self.num_vis_val:
            self.vis_val_batches.append(batch)
        out = self.inference_step(batch, batch_idx)
        self.val_step_outputs.append(out)
        return out

    def on_validation_epoch_end(self):
        outputs = self.val_step_outputs
        outputs = self.inference_epoch_end(outputs, postfix="__val")
        # self.log("loss__val", outputs["loss__val"])
        self.log_dict(outputs)  # type: ignore
        self.val_step_outputs.clear()  # free memory
        return outputs

    def inference_step(self, batch, batch_idx):
        if self.training:
            self.eval()
        with torch.no_grad():
            inputs, targets, meta_info = batch
            out, loss = self.forward(inputs, targets, meta_info, "test")
            return {"out_dict": out, "loss": loss}

    def inference_epoch_end(self, out_list, postfix):
        if not self.started_training:
            self.started_training = True
            result = push_checkpoint_metric(self.tracked_metric, self.metric_init_val)
            return result

        # unpack
        outputs, loss_dict = pl_utils.reform_outputs(out_list)

        if "test" in postfix:
            per_img_metric_dict = {}
            for k, v in outputs.items():
                if "metric." in k:
                    per_img_metric_dict[k] = np.array(v)

        metric_dict = {}
        for k, v in outputs.items():
            if "metric." in k:
                metric_dict[k] = np.nanmean(np.array(v))

        loss_metric_dict = {}
        loss_metric_dict.update(metric_dict)
        loss_metric_dict.update(loss_dict)
        loss_metric_dict = xdict(loss_metric_dict).postfix(postfix)

        log_dict(
            self.experiment,
            loss_metric_dict,
            step=self.global_step,
        )

        if self.args.interface_p is None and "test" not in postfix:
            result = push_checkpoint_metric(
                self.tracked_metric, loss_metric_dict[self.tracked_metric]
            )
            self.log(self.tracked_metric, result[self.tracked_metric])

        if not self.args.no_vis:
            print("Rendering train images")
            self.visualize_batches(self.vis_train_batches, "_train", False)
            print("Rendering val images")
            self.visualize_batches(self.vis_val_batches, "_val", False)

        if "test" in postfix:
            return (
                outputs,
                {"per_img_metric_dict": per_img_metric_dict},
                metric_dict,
            )
        return loss_metric_dict

    def configure_optimizers(self):
        match self.args.optimizer:
            case "adam":
                # assert self.args.weight_decay == 0
                optimizer = torch.optim.Adam(self.parameters(), lr=self.args.lr)
            case "adamw":
                optimizer = torch.optim.AdamW(
                    self.parameters(),
                    lr=self.args.lr,
                    weight_decay=self.args.weight_decay,
                )
            case _:
                raise ValueError(f"Optimizer {self.args.optimizer} not supported")
        match self.args.lr_scheduler:
            case "step":
                scheduler = optim.lr_scheduler.MultiStepLR(
                    optimizer,
                    self.args.lr_dec_epoch,
                    gamma=self.args.lr_decay,
                    # verbose=True,
                )
            case "cosine":
                total_steps = self.trainer.estimated_stepping_batches
                assert isinstance(total_steps, int)
                warmup_steps = int(total_steps * self.args.lr_warmup_steps)
                if warmup_steps == 0:
                    # this is necessary because LinearLR.__init__ already modifies the optimizer's lr
                    scheduler = {
                        "scheduler": optim.lr_scheduler.CosineAnnealingLR(
                            optimizer,
                            T_max=total_steps,
                            eta_min=self.args.lr_min,
                        ),
                        "interval": "step",
                    }
                else:
                    remaining_steps = total_steps - warmup_steps
                    scheduler = {
                        "scheduler": optim.lr_scheduler.SequentialLR(
                            optimizer,
                            schedulers=[
                                optim.lr_scheduler.LinearLR(
                                    optimizer,
                                    start_factor=self.args.lr_warmup / self.args.lr,
                                    end_factor=1,
                                    total_iters=warmup_steps,
                                ),
                                optim.lr_scheduler.CosineAnnealingLR(
                                    optimizer,
                                    T_max=remaining_steps,
                                    eta_min=self.args.lr_min,
                                ),
                            ],
                            milestones=[warmup_steps],
                        ),
                        "interval": "step",
                    }
            case "1cycle":
                scheduler = {
                    "scheduler": optim.lr_scheduler.OneCycleLR(
                        optimizer,
                        max_lr=self.args.lr,
                        total_steps=self.trainer.estimated_stepping_batches,
                        # pct_start=0.05,
                        # anneal_strategy="linear",
                        # verbose=True,
                    ),
                    "interval": "step",
                }
            case _:
                raise ValueError(
                    f"Learning rate scheduler {self.args.lr_scheduler} not supported"
                )
        return [optimizer], [scheduler]

    def visualize_batches(self, batches, postfix, no_tqdm=True):
        im_list = []
        if self.training:
            self.eval()

        tic = time.time()
        for batch_idx, batch in enumerate(batches):
            with torch.no_grad():
                inputs, targets, meta_info = batch
                vis_dict = self.forward(inputs, targets, meta_info, "vis")
                for vis_fn in self.vis_fns:
                    curr_im_list = vis_fn(
                        vis_dict,
                        self.max_vis_examples,
                        self.renderer,
                        postfix=postfix,
                        no_tqdm=no_tqdm,
                    )
                    im_list += curr_im_list
                print("Rendering: %d/%d" % (batch_idx + 1, len(batches)))

        self.push_images(im_list)
        print("Done rendering (%.1fs)" % (time.time() - tic))
        return im_list

    def push_images(self, images):
        for logger in self.loggers:
            if isinstance(logger, WandbLogger):
                for image in images:
                    logger.log_image(image["fig_name"], [image["im"]])
        # comet_push_images(self.experiment, images, self.global_step)
