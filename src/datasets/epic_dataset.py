
import cv2
import torch
import pickle
import numpy as np
from torch.utils.data import Dataset

from src.parsers.parser import construct_args
from src.datasets.arctic_dataset import Normalize
from common.data_utils import read_img, read_img_reshape, convert_hand_crop_to_tensor


class EpicDataset(Dataset):
    def __init__(self, args, split, seq=None):
        self.split = split
        pickle_path = './data/epic_data/training_pkls/epic_contact_v3_01-06-26_parallel_{}_20260611.pkl'
        if split == 'train':
            self.data = pickle.load(open(pickle_path.format('train'), 'rb'))
        else:
            self.data = pickle.load(open(pickle_path.format('test'), 'rb'))
        self.mapping = {i: key for i, key in enumerate(self.data.keys())}
        print(f'=====> EpicDataset {split} set loaded with {len(self.mapping)} samples.')
        self.args = args
        self.normalise_img = Normalize(mean=self.args.img_norm_mean, std=self.args.img_norm_std)
        self.mesh_data = pickle.load(open('./data/epic_data/kps_mesh_3d_bb_v2.pkl', 'rb'))

    def __len__(self):
        return len(self.mapping)
 
    def __getitem__(self, idx):
        img_size = 224
        focal_length = 5000.0
        principal_point = (img_size / 2, img_size / 2)
        scaled_focal_x = focal_length * (224 / 854) # original image size is 854x480
        scaled_focal_y = focal_length * (224 / 480)
        K = np.array([
            [scaled_focal_x, 0, principal_point[0]],
            [0, scaled_focal_y, principal_point[1]],
            [0, 0, 1]
        ])
        inputs = dict()
        meta_info = dict()
        meta_info['intrinsics'] = torch.from_numpy(K).float().unsqueeze(0)
        data = dict(self.data[self.mapping[idx]])  # shallow copy: avoid mutating cached sample on squeeze
        img, img_status = read_img(data['img_path'], (img_size, img_size, 3))
        assert img_status, f"Failed to load image {data['img_path']} for index {idx}"
        cv_img = cv2.resize(img, (img_size, img_size))
        obj_img = np.transpose(cv_img, (2, 0, 1)) / 255.0
        inputs['img'] = self.normalise_img(torch.from_numpy(obj_img).float())
        right_hand_crop, right_status, left_hand_crop, left_status = self.load_hand_crops(
            data['right_img_path'].replace('./', ''),
            data['left_img_path'].replace('./', '')
        )
        if data['right_valid'] == 1.0:
            assert right_status, f"Right hand crop loading failed for index {idx}"
        if data['left_valid'] == 1.0:
            assert left_status, f"Left hand crop loading failed for index {idx}"
        inputs['right_hand'] = right_hand_crop
        inputs['left_hand'] = left_hand_crop
        meta_info['query_names'] = self.mapping[idx].split('_frame_')[0]
        meta_info['diameter'] = data['object.diameter']
        meta_info['imgname'] = meta_info['query_names']
        for key in inputs.keys():
            inputs[key] = inputs[key].unsqueeze(dim=0)

        for key in data.keys():
            if key in ['object.v.cam', 'object.f', 'dist.or', 'dist.ro', 'idx.or', 'idx.ro', 'dist.ol', 'idx.ol']:
                data[key] = data[key].squeeze()
        return inputs, data, meta_info

    def load_hand_crops(self, right_img_path, left_img_path):
        right_img, right_img_status = read_img_reshape(right_img_path, 256)
        left_img, left_img_status = read_img_reshape(left_img_path, 256, flip=True)
        right_tensor = self.normalise_img(convert_hand_crop_to_tensor(right_img))
        left_tensor = self.normalise_img(convert_hand_crop_to_tensor(left_img))
        return right_tensor, right_img_status, left_tensor, left_img_status


if __name__ == "__main__":
    args = construct_args()
    dataset = EpicDataset(args, 'train')
    print(f"Dataset length: {len(dataset)}")
    sample = dataset[0]
