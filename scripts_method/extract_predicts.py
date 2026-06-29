import os
import json
import os.path as op
import sys
from pprint import pformat

import torch
from loguru import logger
from tqdm import tqdm

sys.path.append(".")
import common.thing as thing
import src.extraction.interface as interface
import src.factory as factory
from common.xdict import xdict
from src.parsers.parser import construct_args

# Imports for visualisation
from common.rend_utils import Renderer
from src.callbacks.vis.visualize_arctic import visualize_all

model_dependencies = {
    "423c6057b": "3558f1342",
    "40ae50712": "28bf3642f",
    "546c1e997": "1f9ac0b15",
    "701a72569": "58e200d16",
    "fdc34e6c3": "66417ff6e",
    "49abdaee9": "7d09884c6",
    "5e6f6aeb9": "fb59bac27",
    "ec90691f8": "782c39821",
}


def main():
    args = construct_args()

    args.experiment = None
    args.exp_key = "xxxxxxx"

    device = "cuda"
    wrapper = factory.fetch_model(args).to(device)
    assert args.load_ckpt != ""
    wrapper.load_from_ckpt(args.load_ckpt)
    logger.info(f"Loaded weights from {args.load_ckpt}")
    wrapper.eval()
    wrapper.to(device)
    wrapper.model.arti_head.object_tensors.to(device)
    # wrapper.metric_dict = []

    exp_key = op.abspath(args.load_ckpt).split("/")[-3]
    if exp_key in model_dependencies.keys():
        assert (
            args.img_feat_version == model_dependencies[exp_key]
        ), f"Image features used for training ({model_dependencies[exp_key]}) do not match the ones used for the current inference ({args.img_feat_version})"

    if 'final' in args.load_ckpt: # that means we are using the model weights provided
        out_dir = op.join(args.load_ckpt.split("final")[0], "eval")
    else:
        out_dir = op.join(args.load_ckpt.split("checkpoint")[0], "eval")

    with open(
        f"./data/arctic_data/data/splits_json/protocol_{args.setup}.json",
        "r",
    ) as f:
        seqs = json.load(f)[args.run_on]

    logger.info(f"Hyperparameters: \n {pformat(args)}")
    logger.info(f"Seqs to process ({len(seqs)}): {seqs}")

    if "submit_" in args.extraction_mode:
        task = args.extraction_mode.replace('submit_', '')
        task_name = f'{task}_{args.setup}_test'
        out_dir = out_dir.replace('/eval', f'/submit/{task_name}/eval')
        os.makedirs(out_dir, exist_ok=True)

    if args.save_eval_imgs:
        if "final" in args.load_ckpt:
            vis_dir = op.join(args.load_ckpt.split("final")[0], 'qual_results')
        else:
            vis_dir = op.join(args.load_ckpt.split("checkpoints")[0], 'qual_results')
        if not op.exists(vis_dir):
            os.makedirs(vis_dir, exist_ok=True)

    for seq_idx, seq in enumerate(seqs):
        logger.info(f"Processing seq {seq} {seq_idx + 1}/{len(seqs)}")
        out_list = []
        val_loader = factory.fetch_dataloader(args, "val", seq)
        with torch.no_grad():
            for idx, batch in tqdm(enumerate(val_loader), total=len(val_loader)):
                batch = thing.thing2dev(batch, device)
                inputs, targets, meta_info = batch
                if "submit_" in args.extraction_mode:
                    out_dict = wrapper.inference(inputs, meta_info)
                else:
                    out_dict = wrapper.forward(inputs, targets, meta_info, "extract")
                out_dict = xdict(out_dict)
                renderer = Renderer(img_res=args.img_res)
                if args.save_eval_imgs:
                    qual_imgs = visualize_all(out_dict, max_examples=torch.inf, renderer=renderer, postfix=f".png", no_tqdm=False)
                    renderer.delete()
                    for img_item in tqdm(qual_imgs, desc="Saving images"):
                        img = img_item["im"]
                        img_name = img_item["fig_name"]
                        sub_dir = '/'.join(img_name.split('/')[:-1])
                        img_dir = op.join(vis_dir, sub_dir)
                        os.makedirs(img_dir, exist_ok=True)
                        image_path = op.join(img_dir, img_name.split('/')[-1])
                        if os.path.isfile(image_path):
                            continue
                        img.save(image_path)
                if not args.save_eval_imgs:
                    out_list.append(out_dict)

        if not args.save_eval_imgs:
            out = interface.std_interface(out_list)
            interface.save_results(out, out_dir)
        logger.info("Done")

    if 'submit_' in args.extraction_mode:
        import shutil
        zip_name = f'{task_name}'
        zip_path = op.join(out_dir, zip_name).replace(f'/submit/{task_name}/eval/', '/submit/')
        shutil.make_archive(zip_path, 'zip', root_dir=op.dirname(zip_path), base_dir=op.basename(zip_path))
        logger.info(f"Your submission file as exported at {zip_path}.zip")


if __name__ == "__main__":
    main()
