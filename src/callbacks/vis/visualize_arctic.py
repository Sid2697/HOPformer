import matplotlib.pyplot as plt
import numpy as np
import torch

import common.thing as thing
import common.transforms as tf
import common.vis_utils as vis_utils
from common.data_utils import denormalize_images
from common.mesh import Mesh
from common.rend_utils import color2material
from common.torch_utils import unpad_vtensor

mesh_color_dict = {
    "right": [200, 200, 250],
    "left": [100, 100, 250],
    "object": [144, 250, 100],
    "top": [144, 250, 100],
    "bottom": [129, 159, 214],
}


def visualize_rend(
    renderer,
    vertices_r,
    vertices_l,
    mano_faces_r,
    mano_faces_l,
    vertices_o,
    faces_o,
    r_valid,
    l_valid,
    K,
    img,
):
    # render 3d meshes
    mesh_r = Mesh(v=vertices_r, f=mano_faces_r)
    mesh_l = Mesh(v=vertices_l, f=mano_faces_l)
    mesh_o = Mesh(v=thing.thing2np(vertices_o), f=thing.thing2np(faces_o))

    # render only valid meshes
    meshes = []
    mesh_names = []
    if r_valid:
        meshes.append(mesh_r)
        mesh_names.append("right")

    if l_valid:
        meshes.append(mesh_l)
        mesh_names.append("left")
    meshes = meshes + [mesh_o]
    mesh_names = mesh_names + ["object"]

    materials = [color2material(mesh_color_dict[name]) for name in mesh_names]

    # render in image space
    render_img_img = renderer.render_meshes_pose(
        cam_transl=None,
        meshes=meshes,
        image=img,
        materials=materials,
        sideview_angle=None,
        K=K,
    )
    render_img_list = [render_img_img]

    # render rotated meshes
    for angle in list(np.linspace(45, 300, 3)):
        render_img_angle = renderer.render_meshes_pose(
            cam_transl=None,
            meshes=meshes,
            image=None,
            materials=materials,
            sideview_angle=angle,
            K=K,
        )
        render_img_list.append(render_img_angle)

    # cat all images
    render_img = np.concatenate(render_img_list, axis=0)
    return render_img


def visualize_rends(renderer, vis_dict, max_examples):
    # render meshes

    # unpack data
    image_ids = vis_dict["vis.image_ids"]
    right_valid = vis_dict["targets.right_valid"].bool()
    left_valid = vis_dict["targets.left_valid"].bool()
    images = vis_dict["vis.images"].permute(0, 2, 3, 1).numpy()
    gt_vertices_r_cam = vis_dict["targets.mano.v3d.cam.r"]
    gt_vertices_l_cam = vis_dict["targets.mano.v3d.cam.l"]
    mano_faces_r = vis_dict["meta_info.mano.faces.r"]
    mano_faces_l = vis_dict["meta_info.mano.faces.l"]
    pred_vertices_r_cam = vis_dict["pred.mano.v3d.cam.r"]
    pred_vertices_l_cam = vis_dict["pred.mano.v3d.cam.l"]

    # object
    gt_obj_v_cam = unpad_vtensor(
        vis_dict["targets.object.v.cam"], vis_dict["targets.object.v_len"]
    )  # meter
    pred_obj_v_cam = unpad_vtensor(
        vis_dict["pred.object.v.cam"], vis_dict["pred.object.v_len"]
    )
    pred_obj_f = unpad_vtensor(vis_dict["pred.object.f"], vis_dict["pred.object.f_len"])
    K = vis_dict["meta_info.intrinsics"]

    # rendering
    im_list = []
    for idx in range(min(len(image_ids), max_examples)):
        r_valid = right_valid[idx]
        l_valid = left_valid[idx]
        K_i = K[idx]
        image_id = image_ids[idx]

        # render gt
        image_list = []
        image_list.append(images[idx])
        image_gt = visualize_rend(
            renderer,
            gt_vertices_r_cam[idx],
            gt_vertices_l_cam[idx],
            mano_faces_r,
            mano_faces_l,
            gt_obj_v_cam[idx],
            vis_dict['targets.object.f'][idx],
            r_valid,
            l_valid,
            K_i,
            images[idx],
        )
        image_list.append(image_gt)

        # render pred
        image_pred = visualize_rend(
            renderer,
            pred_vertices_r_cam[idx],
            pred_vertices_l_cam[idx],
            mano_faces_r,
            mano_faces_l,
            pred_obj_v_cam[idx],
            pred_obj_f[idx],
            r_valid,
            l_valid,
            K_i,
            images[idx],
        )
        image_list.append(image_pred)

        # stack images into one
        image_pred = vis_utils.im_list_to_plt(
            image_list,
            figsize=(15, 8),
            title_list=["input image", "GT", "pred w/ pred_cam_t"],
        )
        im_list.append(
            {
                "fig_name": f"{image_id}__rend_rvalid={r_valid}, lvalid={l_valid} ",
                "im": image_pred,
            }
        )
    return im_list


def visualize_all(vis_dict, max_examples, renderer, postfix, no_tqdm):
    # unpack
    image_ids = [
        "/".join(key.split("/")[-5:]).replace(".jpg", "")
        for key in vis_dict["meta_info.imgname"]
    ]
    images = denormalize_images(vis_dict["inputs.img"])
    vis_dict.pop("inputs.img", None)
    vis_dict["vis.images"] = images
    vis_dict["vis.image_ids"] = image_ids

    # render 3D meshes
    im_list = visualize_rends(renderer, vis_dict, max_examples)

    # post fix image list
    im_list_postfix = []
    for im in im_list:
        im["fig_name"] += postfix
        im_list_postfix.append(im)

    return im_list
