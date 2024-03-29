import pickle
import os
from typing import Any, Callable, Dict, Hashable, List, Mapping, Optional, Sequence, Union
from monai.config import IndexSelection, KeysCollection, SequenceStr
from monai.transforms import (
    Compose,
    RandCropByPosNegLabeld,
    CropForegroundd,
    SpatialPadd,
    ScaleIntensityRanged,
    RandShiftIntensityd,
    RandFlipd,
    RandAffined,
    RandZoomd,
    RandRotated,
    RandRotate90d,
    RandGaussianNoised,
    RandGaussianSmoothd,
    NormalizeIntensityd,
    MapTransform,
    RandScaleIntensityd,
    RandSpatialCropd,
)
from torch.utils.data import DataLoader, Dataset
import torch
import numpy as np
import nibabel as nib
import torch.nn.functional as F


# 將label二值化
class BinarizeLabeld(MapTransform):
    def __init__(
        self,
        keys: KeysCollection,
        threshold: float = 0.5,
        allow_missing_keys: bool = False,
    ):
        super().__init__(keys, allow_missing_keys)
        self.threshold = threshold

    def __call__(self, data: Mapping[Hashable, torch.Tensor]) -> Dict[Hashable, torch.Tensor]:
        d = dict(data)
        for key in self.key_iterator(d):
            if not isinstance(d[key], torch.Tensor):
                d[key] = torch.as_tensor(d[key])

            dtype = d[key].dtype
            d[key] = (d[key] > self.threshold).to(dtype)
        return d


# 將label四捨五入
# class RoundOff(MapTransform):
#     def __init__(
#         self,
#         keys: KeysCollection,
#         allow_missing_keys: bool = False,
#     ):
#         super().__init__(keys, allow_missing_keys)

#     def __call__(self, data: Mapping[Hashable, torch.Tensor]) -> Dict[Hashable, torch.Tensor]:
#         d = dict(data)
#         for key in self.key_iterator(d):
#             if not isinstance(d[key], torch.Tensor):
#                 d[key] = torch.as_tensor(d[key])

#             dtype = d[key].dtype
#             d[key] = torch.round(d[key]).to(dtype)
#         return d


class MyDataset(Dataset):
    def __init__(self, mode="train", root_dir=None):
        # if source == 1:
        #     if mode == "train":
        #         with open("train_img.pkl", "rb") as f:
        #             self.img_dict = pickle.load(f)
        #         with open("train_seg.pkl", "rb") as f:
        #             self.label_dict = pickle.load(f)
        #     elif mode == "val":
        #         with open("val_img.pkl", "rb") as f:
        #             self.img_dict = pickle.load(f)
        #         with open("val_seg.pkl", "rb") as f:
        #             self.label_dict = pickle.load(f)
        assert root_dir is not None
        self.img_dict = []
        self.label_dict = []
        self.dataset_names = []
        for dataset in os.listdir(root_dir):
            train_dir = os.path.join(root_dir, dataset, mode)
            image_dir = os.path.join(train_dir, "image")
            label_dir = os.path.join(train_dir, "label")

            # 確保資料夾存在
            if os.path.exists(image_dir) and os.path.exists(label_dir):
                # 獲取所有.npy檔案的路徑
                for file in os.listdir(image_dir):
                    if file.endswith(".npy"):
                        self.img_dict.append(os.path.join(image_dir, file))
                        self.label_dict.append(os.path.join(label_dir, file))
                        self.dataset_names.append(dataset)
        self.spatial_index = [2, 1, 0]
        self.target_spacing = [1, 1, 1]
        self.rand_crop_spatial_size = (256, 256, 256)
        self.split = mode

    def __len__(self):
        return len(self.img_dict)

    def __getitem__(self, idx):
        img_path = self.img_dict[idx]
        label_path = self.label_dict[idx]
        # if self.source==1:
        #     name = img_path.split("\\")[5]
        # elif self.source==2:
        name = self.dataset_names[idx]
        name_with_idx = img_path.split("\\")[-1]

        if name == "Task03_Liver":
            transforms = self.get_transforms(intensity_range=[-46, 165], global_mean=59.436657, global_std=40.168667)
        elif name == "Task06_Lung":
            transforms = self.get_transforms(intensity_range=[-1024, 326], global_mean=-158.4075, global_std=324.82632)
        elif name == "Task07_Pancreas":
            transforms = self.get_transforms(intensity_range=[-42, 195], global_mean=71.4724, global_std=57.318504)
        elif name == "Task08_HepaticVessel":
            transforms = self.get_transforms(intensity_range=[-6, 202], global_mean=84.727585, global_std=40.00273)
        elif name == "Task09_Spleen":
            transforms = self.get_transforms(intensity_range=[-41, 176], global_mean=99.28502, global_std=39.468586)
        elif name == "Task10_Colon":
            transforms = self.get_transforms(intensity_range=[-30, 166], global_mean=65.17504, global_std=32.6512)
        else:
            raise ValueError("Invalid image name")

        # if self.source ==1:
        #     img_vol = nib.load(img_path)
        #     img = img_vol.get_fdata().astype(np.float32).transpose(self.spatial_index)
        #     img_spacing = tuple(np.array(img_vol.header.get_zooms())[self.spatial_index])

        #     seg_vol = nib.load(label_path)
        #     seg = seg_vol.get_fdata().astype(np.float32).transpose(self.spatial_index)

        #     img[np.isnan(img)] = 0
        #     seg[np.isnan(seg)] = 0

        #     # 只保留腫瘤標籤
        #     if name in ["Task03_Liver", "Task07_Pancreas", "Task08_HepaticVessel"]:
        #         seg = (seg == 2).astype(np.float32)
        #     else:
        #         seg = (seg == 1).astype(np.float32)

        # elif self.source==2:
        img = np.load(img_path)
        seg = np.load(label_path)

        # 將numpy array轉換為torch tensor
        img = torch.from_numpy(img)
        seg = torch.from_numpy(seg)

        # if self.source==1:
        #     if (np.max(img_spacing) / np.min(img_spacing) > 8) or (np.max(self.target_spacing / np.min(self.target_spacing) > 8)):
        #         # resize 2D
        #         img_tensor = F.interpolate(
        #             input=torch.tensor(img[:, None, :, :]),
        #             scale_factor=tuple([img_spacing[i] / self.target_spacing[i] for i in range(1, 3)]),
        #             mode="bilinear",
        #         )

        #         if self.split != "test":
        #             seg_tensor = F.interpolate(
        #                 input=torch.tensor(seg[:, None, :, :]),
        #                 scale_factor=tuple([img_spacing[i] / self.target_spacing[i] for i in range(1, 3)]),
        #                 mode="bilinear",
        #             )
        #         img = (
        #             F.interpolate(
        #                 input=img_tensor.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous(),
        #                 scale_factor=(img_spacing[0] / self.target_spacing[0], 1, 1),
        #                 mode="trilinear",
        #             )
        #             .squeeze(0)
        #             .numpy()
        #         )

        #         if self.split != "test":
        #             seg = (
        #                 F.interpolate(
        #                     input=seg_tensor.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous(),
        #                     scale_factor=(img_spacing[0] / self.target_spacing[0], 1, 1),
        #                     mode="trilinear",
        #                 )
        #                 .squeeze(0)
        #                 .numpy()
        #             )
        #     else:
        #         img = (
        #             F.interpolate(
        #                 input=torch.tensor(img[None, None, :, :, :]),
        #                 scale_factor=tuple([img_spacing[i] / self.target_spacing[i] for i in range(3)]),
        #                 mode="trilinear",
        #             )
        #             .squeeze(0)
        #             .numpy()
        #         )
        #         if self.split != "test":
        #             seg = (
        #                 F.interpolate(
        #                     input=torch.tensor(seg[None, None, :, :, :]),
        #                     scale_factor=tuple([img_spacing[i] / self.target_spacing[i] for i in range(3)]),
        #                     mode="trilinear",
        #                 )
        #                 .squeeze(0)
        #                 .numpy()
        #             )

        # if (self.aug and self.split == "train") or ((self.do_val_crop and self.split == "val")):
        trans_dict = transforms({"image": img, "label": seg})[0]
        img_aug, seg_aug = trans_dict["image"], trans_dict["label"]
        # else:
        #     trans_dict = self.transforms({"image": img, "label": seg})
        #     img_aug, seg_aug = trans_dict["image"], trans_dict["label"]

        seg_aug = seg_aug.squeeze()
        img_aug = img_aug.repeat(3, 1, 1, 1)

        return img_aug, seg_aug, name, name_with_idx

    def get_transforms(self, intensity_range=None, global_mean=None, global_std=None):
        transforms = [
            ScaleIntensityRanged(
                keys=["image"],
                a_min=intensity_range[0],
                a_max=intensity_range[1],
                b_min=intensity_range[0],
                b_max=intensity_range[1],
                clip=True,
            ),
        ]

        if self.split == "train":
            transforms.extend(
                [
                    RandShiftIntensityd(
                        keys=["image"],
                        offsets=20,
                        prob=0.5,
                    ),
                    CropForegroundd(
                        keys=["image", "label"],
                        source_key="image",
                        select_fn=lambda x: x > intensity_range[0],
                        allow_smaller=False,
                    ),
                    NormalizeIntensityd(keys=["image"], subtrahend=global_mean, divisor=global_std),
                ]
            )
            transforms.extend(
                [
                    RandRotated(
                        keys=["image", "label"],
                        prob=0.3,
                        range_x=30 / 180 * np.pi,
                        keep_size=False,
                    ),
                    RandZoomd(
                        keys=["image", "label"],
                        prob=0.3,
                        min_zoom=[1, 0.9, 0.9],
                        max_zoom=[1, 1.1, 1.1],
                        mode=["trilinear", "trilinear"],
                    ),
                ]
            )
            transforms.extend(
                [
                    BinarizeLabeld(keys=["label"]),
                    SpatialPadd(
                        keys=["image", "label"],
                        spatial_size=[round(i * 1.2) for i in self.rand_crop_spatial_size],
                    ),
                    RandCropByPosNegLabeld(
                        keys=["image", "label"],
                        spatial_size=[round(i * 1.2) for i in self.rand_crop_spatial_size],
                        label_key="label",
                        pos=1,
                        neg=0,
                        num_samples=1,
                    ),
                    RandSpatialCropd(
                        keys=["image", "label"],
                        roi_size=self.rand_crop_spatial_size,
                        random_size=False,
                    ),
                    # RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
                    # RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
                    # RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
                    RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
                ]
            )
        elif self.split == "val":
            transforms.extend(
                [
                    SpatialPadd(
                        keys=["image", "label"],
                        spatial_size=[i for i in self.rand_crop_spatial_size],
                    ),
                    RandCropByPosNegLabeld(
                        keys=["image", "label"],
                        spatial_size=self.rand_crop_spatial_size,
                        label_key="label",
                        pos=1,
                        neg=0,
                        num_samples=1,
                    ),
                    NormalizeIntensityd(keys=["image"], subtrahend=global_mean, divisor=global_std),
                    BinarizeLabeld(keys=["label"]),
                ]
            )
        else:
            raise NotImplementedError

        transforms = Compose(transforms)

        if self.split == "val":
            return transforms.set_random_state(seed=687)

        return transforms


if __name__ == "__main__":
    dataset = MyDataset("train")
    print(len(dataset))
