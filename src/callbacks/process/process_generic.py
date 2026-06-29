import torch

import src.utils.interfield as inter


def prepare_interfield(targets, max_dist):
    dist_min = torch.tensor(0.0, device=targets["mano.v3d.cam.r"].device)
    dist_max = torch.tensor(max_dist, device=targets["mano.v3d.cam.r"].device)
    dist_ro, dist_ro_idx = inter.compute_dist_mano_to_obj(
        targets["mano.v3d.cam.r"],
        targets["object.v.cam"].to(targets["mano.v3d.cam.r"].device),
        targets["object.v_len"].to(targets["mano.v3d.cam.r"].device),
        dist_min,
        dist_max,
    )
    dist_lo, dist_lo_idx = inter.compute_dist_mano_to_obj(
        targets["mano.v3d.cam.l"],
        targets["object.v.cam"].to(targets["mano.v3d.cam.l"].device),
        targets["object.v_len"].to(targets["mano.v3d.cam.l"].device),
        dist_min,
        dist_max,
    )
    dist_or, dist_or_idx = inter.compute_dist_obj_to_mano(
        targets["mano.v3d.cam.r"],
        targets["object.v.cam"].to(targets["mano.v3d.cam.r"].device),
        targets["object.v_len"].to(targets["mano.v3d.cam.r"].device),
        dist_min,
        dist_max,
    )
    dist_ol, dist_ol_idx = inter.compute_dist_obj_to_mano(
        targets["mano.v3d.cam.l"],
        targets["object.v.cam"].to(targets["mano.v3d.cam.l"].device),
        targets["object.v_len"].to(targets["mano.v3d.cam.l"].device),
        dist_min,
        dist_max,
    )

    targets["dist.ro"] = torch.nan_to_num(dist_ro, posinf=0, neginf=0)
    targets["dist.lo"] = torch.nan_to_num(dist_lo, posinf=0, neginf=0)
    targets["dist.or"] = torch.nan_to_num(dist_or, posinf=0, neginf=0)
    targets["dist.ol"] = torch.nan_to_num(dist_ol, posinf=0, neginf=0)

    targets["idx.ro"] = dist_ro_idx
    targets["idx.lo"] = dist_lo_idx
    targets["idx.or"] = dist_or_idx
    targets["idx.ol"] = dist_ol_idx
    return targets
