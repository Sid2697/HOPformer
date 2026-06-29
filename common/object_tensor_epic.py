
import os
import sys
import time
import json
import torch
import pickle
import trimesh
import numpy as np
import torch.nn as nn
from tqdm import tqdm

sys.path = ['.'] + sys.path
import common.thing as thing
from common.xdict import xdict
from common.torch_utils import pad_tensor_list
from common.rot import matrix_to_quaternion, quaternion_apply

keypoints_file = './data/epic_data/kps_mesh_3d_bb_v2.pkl' # contains keypoints, meshes, and 3D boundig boxes for all object (original, NOT the scaled version)
EPIC_CONTACTS = './data/epic_data/epic_contact_v3_01-06-26/'
FINAL_PKL = './data/epic_data/training_pkls/epic_contact_v3_01-06-26_parallel_20260611_keys.pkl'
OBJ_TENSORS_CACHE = './data/epic_data/training_pkls/epic_contact_v3_01-06-26_parallel_20260611_object_tensor.pkl'


class ObjectTensorsEPIC(nn.Module):
    def __init__(self, epic_keys=None, args=None, final_pkl=FINAL_PKL):
        super(ObjectTensorsEPIC, self).__init__()
        self.obj_tensors = None
        self.args = args
        self._epic_keys = epic_keys
        self._final_pkl_keys = final_pkl
        self.dev = None
    
    def _ensure_obj_tensors(self):
        if self.obj_tensors is not None:
            return

        if self._epic_keys is None:
            self._epic_keys = pickle.load(open(self._final_pkl_keys, 'rb'))

        self.obj_tensors = thing.thing2dev(
            construct_obj_tensors(self._epic_keys),
            'cpu',
        )
    
    def forward(
        self,
        global_orient,
        transl,
        query_names,
        fwd_template,
    ):
        self._ensure_obj_tensors()
        self._sanity_check(global_orient, transl, query_names, fwd_template)
        out = xdict()
        obj_idx = np.array(
            [self.obj_tensors["names"].index(name) for name in query_names]
        )
        out["diameter"] = self.obj_tensors["diameter"][obj_idx]
        out["f"] = self.obj_tensors["f"][obj_idx]
        out["f_len"] = self.obj_tensors["f_len"][obj_idx]
        out["v_len"] = self.obj_tensors["v_len"][obj_idx]
        max_len = out["v_len"].max()
        out["v"] = self.obj_tensors["v"][obj_idx][:, :max_len]
        out["mask"] = self.obj_tensors["mask"][obj_idx][:, :max_len]
        if fwd_template:
            return out
        quat_global = matrix_to_quaternion(global_orient.view(-1, 3, 3))

        tf_dict = xdict()
        tf_dict["v"] = out["v"].clone()
        tf_dict["kp3d"] = self.obj_tensors['kp'][obj_idx]
        tf_dict["bbox3d"] = self.obj_tensors['bbox3d'][obj_idx]
        for key, val in tf_dict.items():
            val_rot = quaternion_apply(quat_global[:, None, :], val)
            if transl is not None:
                val_rot = val_rot + transl[:, None, :]
            tf_dict.overwrite(key, val_rot)
        v_tensor = tf_dict["v"].clone()
        kp3d = tf_dict["kp3d"].clone()
        bbox = tf_dict["bbox3d"].clone()
        out.overwrite("v", v_tensor)
        out.overwrite("kp3d", kp3d)
        out.overwrite("bbox3d", bbox)
        return out

    def _sanity_check(self, global_orient, transl, query_names, fwd_template):
        if not fwd_template:
            batch_size = global_orient.shape[0]
            if transl is not None:
                transl = transl * 1000
                assert isinstance(transl, torch.Tensor)
                assert transl.shape == (batch_size, 3)
            assert global_orient.shape == (batch_size, 3, 3)
            assert len(query_names) == batch_size


def construct_obj(obj_name, video_name, mesh_data):
    mesh_path = f'{EPIC_CONTACTS}/{video_name}/obj_mesh.obj'
    transform_path = f'{EPIC_CONTACTS}/{video_name}/transform.json'
    if '.mp4' in obj_name:
        obj_name = obj_name.replace('.mp4', '')
    keypoints_data = mesh_data[obj_name]['kps_idx']
    mesh = trimesh.load(mesh_path, process=False, force='mesh')
    inverse_transform = get_inverse_transform(transform_path)
    mesh = mesh.apply_transform(inverse_transform)
    mesh_v = torch.FloatTensor(mesh.vertices)
    mesh_f = torch.LongTensor(mesh.faces)
    bbox = torch.FloatTensor(mesh.bounding_box_oriented.vertices)
    kp = torch.FloatTensor(mesh.vertices[keypoints_data])
    diameter = mesh.bounding_sphere.primitive.radius * 2
    return {'name': obj_name, 'obj_name': obj_name, 'v': mesh_v, 'f': mesh_f, 'diameter': diameter, 'kp': kp, 'bbox3d': bbox}


def get_inverse_transform(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
        matrix = np.array(data["transform"], dtype=np.float32)
        assert matrix.shape == (4, 4), "Matrix must be 4x4"
    R = matrix[:3, :3]
    t = matrix[:3, 3]
    R_inv = R.T
    t_inv = -R_inv @ t
    T_inv = np.eye(4)
    T_inv[:3, :3] = R_inv
    T_inv[:3, 3] = t_inv
    return T_inv


def construct_obj_tensors(video_names):
    if os.path.exists(OBJ_TENSORS_CACHE):
        cache_payload = torch.load(OBJ_TENSORS_CACHE, map_location='cpu')
        if (
            isinstance(cache_payload, dict)
            and 'video_names' in cache_payload
            and 'obj_tensors' in cache_payload
            and cache_payload['video_names'] == video_names
        ):
            print(f'Loading cached obj_tensors from {OBJ_TENSORS_CACHE}')
            return cache_payload['obj_tensors']
        else:
            print('OBJ_TENSORS_CACHE exists but does not match requested video_names. Rebuilding cache...')

    obj_list = list() 
    mesh_data = pickle.load(open(keypoints_file, 'rb'))
    cache = dict()
    for k in tqdm(video_names, desc='Loading EPIC object meshes'):
        video_name = k.split('_frame_')[0]
        if video_name in cache:
            obj = cache[video_name]
            obj_list.append(obj)
            continue
        obj_name = k.split('_')[5]
        obj = construct_obj(obj_name, video_name, mesh_data)
        obj_list.append(obj)
        cache[video_name] = obj
    v_list = []
    f_list = []
    kp_list = []
    bbox_list = []
    diameter_list = []
    for obj in obj_list:
        v_list.append(obj['v'])
        f_list.append(obj['f'])
        diameter_list.append(torch.FloatTensor(np.array(obj['diameter'])))
        kp_list.append(obj['kp'])
        bbox_list.append(obj['bbox3d'])
    v_list, v_len_list = pad_tensor_list(v_list)
    max_len = v_len_list.max()
    mask = torch.zeros(len(obj_list), max_len)
    for idx, vlen in enumerate(v_len_list):
        mask[idx, :vlen] = 1.0
    diameter_list = torch.stack(diameter_list, dim=0)
    f_list, f_len_list = pad_tensor_list(f_list)
    kp_list = torch.stack(kp_list, dim=0)
    bbox_list = torch.stack(bbox_list, dim=0)
    video_names_ = [item.split('_frame_')[0] for item in video_names]
    obj_tensors = {
        "names": video_names_,
        "v": v_list.float(),
        "f": f_list,
        "f_len": f_len_list,
        "v_len": v_len_list,
        "diameter": diameter_list.float(),
        "mask": mask,
        "z_axis": torch.FloatTensor(np.array([0, 0, -1])).view(1, 3),
        "kp": kp_list.float(),
        "bbox3d": bbox_list.float(),
    }
    torch.save(
        {
            'video_names': video_names,
            'obj_tensors': obj_tensors,
        },
        OBJ_TENSORS_CACHE,
    )
    print(f'Saved obj_tensors cache to {OBJ_TENSORS_CACHE}')
    return obj_tensors
