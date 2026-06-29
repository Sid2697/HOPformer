import sys
sys.path.append(".")

import torch
import os.path as op
from tqdm import tqdm
from loguru import logger
import common.thing as thing
from common.xdict import xdict
from pprint import pformat
import src.extraction.interface as interface

import src.factory as factory
from src.parsers.parser import construct_args


def main():
    args = construct_args()
    args.experiment = None
    device='cuda'
    wrapper = factory.fetch_model(args).to(device)
    assert args.load_ckpt != ""
    wrapper.load_from_ckpt(args.load_ckpt)
    logger.info(f"Loaded weights from {args.load_ckpt}")
    wrapper.eval()
    wrapper.to(device)
    wrapper.model.arti_head.object_tensors.to(device)
    wrapper.eval()

    logger.info(f'Hyperparameters: \n {pformat(args)}')
    
    val_loader = factory.fetch_dataloader(args, mode='val')
    out_list = []
    out_dir = op.join(args.load_ckpt.split("checkpoints")[0], "eval_epic")

    with torch.no_grad():
        for idx, batch in tqdm(enumerate(val_loader), total=len(val_loader)):
            batch = thing.thing2dev(batch, device)
            inputs, targets, meta_info = batch
            out_dict = wrapper.forward(inputs, targets, meta_info, 'extract')
            out_dict = xdict(out_dict)
            out_list.append(out_dict)
        out = interface.std_interface_multi_video(out_list)
        interface.save_results(out, out_dir)
        logger.info('done')


if __name__ == "__main__":
    main()

# python scripts_method/extract_predicts_epic.py --setup p2 --method transformer_sf --load_ckpt logs/epic_train_full_lr-3e-5_4-gpu_adamw-lrs_after-overfit_only-right_13-11-25/checkpoints/epoch\=61-step\=8866.ckpt --run_on val --extraction_mode eval_pose --backbone vit-g --decoder_depth 12