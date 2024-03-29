from my_dataset_v1 import MyDataset
from torch.utils.data import DataLoader
import torch.utils.checkpoint as cp
import torch.nn as nn
from einops import rearrange
import torch
from Deform_DETR import DetectionHead, SetCriterion
from models.matcher import build_matcher
import numpy as np
from util.box_ops import box_xyzxyz_to_cxcyczwhd,box_cxcyczwhd_to_xyzxyz
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR
from tqdm import tqdm
import logging
from scipy.ndimage import label
from torch.cuda.amp import GradScaler, autocast
from collections import defaultdict
import matplotlib.pyplot as plt
logger = logging.getLogger(__name__)


class SpatialPriorModule(nn.Module):
    def __init__(self, inplanes=64, embed_dim=384, with_cp=False):
        super().__init__()
        self.with_cp = with_cp

        self.stem = nn.Sequential(
            *[
                nn.Conv3d(3, inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv3d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm3d(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv3d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm3d(inplanes),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
            ]
        )
        self.conv2 = nn.Sequential(
            *[
                nn.Conv3d(inplanes, 2 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(2 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.conv3 = nn.Sequential(
            *[
                nn.Conv3d(2 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(4 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.conv4 = nn.Sequential(
            *[
                nn.Conv3d(4 * inplanes, 8 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(8 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.fc1 = nn.Conv3d(inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc2 = nn.Conv3d(2 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc3 = nn.Conv3d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc4 = nn.Conv3d(8 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):
        def _inner_forward(x):
            c1 = self.stem(x)  # torch.Size([1, 32, 64, 64, 64])
            c2 = self.conv2(c1)  # torch.Size([1, 64, 32, 32, 32])
            c3 = self.conv3(c2)  # torch.Size([1, 128, 16, 16, 16])
            c4 = self.conv4(c3)  # torch.Size([1, 256, 8, 8, 8])
            c1 = self.fc1(c1)
            c2 = self.fc2(c2)
            c3 = self.fc3(c3)
            c4 = self.fc4(c4)

            # bs, dim, _, _, _ = c1.shape
            # c2 = c2.view(bs, dim, -1).transpose(1, 2)  # 8s
            # c3 = c3.view(bs, dim, -1).transpose(1, 2)  # 16s
            # c4 = c4.view(bs, dim, -1).transpose(1, 2)  # 32s

            return c2, c3, c4

        if self.with_cp:
            outs = cp.checkpoint(_inner_forward, x, use_reentrant=False)
        else:
            outs = _inner_forward(x)
        return outs


class TopDown(nn.Module):
    def __init__(self, num_output_channels):
        super(TopDown, self).__init__()
        # self.upconv4 = nn.ConvTranspose3d(num_output_channels, num_output_channels, kernel_size=3, stride=2, padding=1, output_padding=1)
        # self.upconv3 = nn.ConvTranspose3d(num_output_channels, num_output_channels, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.upconv4 = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        self.upconv3 = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        self.pool2 = nn.AdaptiveMaxPool3d((16, 16, 16))
        self.pool3 = nn.AdaptiveMaxPool3d((16, 16, 16))
        self.pool4 = nn.AdaptiveMaxPool3d((16, 16, 16))

    def forward(self, c2, c3, c4):
        p4 = c4
        p3 = self.upconv4(c4) + c3
        p2 = self.upconv3(p3) + c2

        # AdaptiveMaxPool3d
        p2 = self.pool2(p2)
        p3 = self.pool3(p3)
        p4 = self.pool4(p4)

        return p2, p3, p4

def random_shift_bbox(bbox, d=0):
    # 對前三項進行減少操作
    subtract_vals = torch.randint(0, d+1, (1, 3))
    bbox[:, :3] -= subtract_vals

    # 對後三項進行增加操作
    add_vals = torch.randint(0, d+1, (1, 3))
    bbox[:, 3:] += add_vals
    return bbox

structure = np.full((3, 3, 3), True, dtype=bool)

def find_extreme_coords_v2(mask):
    """
    - input
      - mask: [256,256,256], dim axis = d,h,w
    - return
      - coords: [N, 6]
      - extreme: [1, 6]
    """
    # 使用label函數計算連通區域
    labeled_array, num_features = label(mask, structure=structure)

    if num_features == 0:
        return None, None

    # 初始化座標列表和極值列表
    coords = []

    # 遍歷每個連通區域
    for region in range(1, num_features + 1):
        # 找到該區域的索引
        indices = np.where(labeled_array == region)

        # 計算該區域的最小和最大座標
        x1, x2 = np.min(indices[1]), np.max(indices[1])
        y1, y2 = np.min(indices[2]), np.max(indices[2])
        z1, z2 = np.min(indices[0]), np.max(indices[0])

        # 將座標和極值添加到列表中
        coords.append([x1, y1, z1, x2, y2, z2])

    # 將座標和極值列表轉換為numpy陣列
    coords = np.array(coords)
    top_left = np.min(coords[:, :3], axis=0)
    bottom_right = np.max(coords[:, 3:], axis=0)
    min_max = np.concatenate((top_left, bottom_right), axis=0)

    coords = torch.from_numpy(coords).type(torch.int32)
    min_max = torch.from_numpy(min_max[None, :]).type(torch.int32)
    coords = random_shift_bbox(coords)
    min_max = random_shift_bbox(min_max)

    # 將座標限制在指定範圍內，因為有位移
    coords = torch.clamp(coords, 0, 255).type(torch.int32)
    min_max = torch.clamp(min_max, 0, 255).type(torch.int32)
    
    return coords, min_max


def main():
    logging.basicConfig(filename="loss.log", level=logging.INFO)
    scaler = GradScaler()

    train_data = MyDataset("train", "ds")
    val_data = MyDataset("val", "ds")
    train_data = DataLoader(train_data, batch_size=1, shuffle=True, num_workers=8, pin_memory=True, persistent_workers=True)
    val_data = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    spm = SpatialPriorModule(inplanes=32, embed_dim=768, with_cp=False).to("cuda")
    td = TopDown(num_output_channels=768).to("cuda")

    detection_head = DetectionHead().to("cuda")

    parameters = []
    parameters += [i for i in spm.parameters() if i.requires_grad == True]
    parameters += [i for i in td.parameters() if i.requires_grad == True]
    parameters += [i for i in detection_head.parameters() if i.requires_grad == True]
    optimizer = AdamW(parameters, lr=4e-4, weight_decay=0)
    scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=0.01, total_iters=200)
    

    matcher = build_matcher(set_cost_class=2, set_cost_bbox=5, set_cost_giou=2)
    weight_dict = {"loss_ce": 2, "loss_bbox": 5, "loss_giou": 2}

    losses = ["labels", "boxes", "cardinality"]
    # num_classes, matcher, weight_dict, losses, focal_alpha=0.25
    criterion = SetCriterion(2, matcher, weight_dict, losses, focal_alpha=0.25).to("cuda")
    dd = defaultdict(list)
    for epoch in range(100):
        # 設定訓練模式
        spm.train()
        td.train()
        detection_head.train()
        train_loss, a, b, c = 0, 0, 0, 0
        train_pbar = tqdm(train_data, total=len(train_data), desc=f"Epoch {epoch+1} Train")
        for idx, (img, seg, name, name_with_idx) in enumerate(train_pbar):
            with autocast():
                img = img.to("cuda")
                cs = spm(img)  # size of 32, 16, 8
                srcs = td(*cs)  # size

                out_dict = detection_head(srcs)
                # print("Deform DETR Done!")

                coords,_ = find_extreme_coords_v2(seg.squeeze())
                if coords is None:
                    print("No Coord Exists!")
                    coords = torch.tensor([[120, 120, 130, 160, 160, 170]]).type(torch.int32)
                coords_center = box_xyzxyz_to_cxcyczwhd(coords) / 255
                coords_center = coords_center.to("cuda").float()
                targets = [{"labels": torch.tensor([1]).repeat(len(coords_center)).to("cuda"), "boxes": coords_center}]  # TODO: 改成多小框，無大框，大框最後自己合併
                
                loss_dict = criterion(out_dict, targets)

                if epoch>90:
                    with torch.no_grad():
                        src_boxes, target_boxes = loss_dict["matched_coords"]
                        src_boxes = (box_cxcyczwhd_to_xyzxyz(src_boxes)*255).detach().cpu().numpy().astype(int)
                        target_boxes = (box_cxcyczwhd_to_xyzxyz(target_boxes)*255).detach().cpu().numpy().astype(int)
                        logger.info(f"{name_with_idx}, \ntarget_box: {target_boxes}\npred_box: {src_boxes}")

                losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

            train_loss += losses.detach().cpu().numpy()
            a += loss_dict["loss_ce"].detach().cpu().numpy()
            b += loss_dict["loss_bbox"].detach().cpu().numpy()
            c += loss_dict["loss_giou"].detach().cpu().numpy()

            # 反向傳播
            optimizer.zero_grad()
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        train_loss /= len(train_data)
        a /= len(train_data)
        b /= len(train_data)
        c /= len(train_data)
        dd["train_loss_ce"].append(a)
        dd["train_loss_bbox"].append(b)
        dd["train_loss_giou"].append(c)
        logger.info(f"Epoch: {epoch+1}, Avg Train Loss: {train_loss}, loss_ce: {a}, loss_bbox: {b}, loss_giou: {c}")

        # 驗證階段
        spm.eval()
        td.eval()
        detection_head.eval()
        val_loss, a, b, c = 0, 0, 0, 0
        val_pbar = tqdm(val_data, total=len(val_data), desc="Validation")
        with torch.no_grad():
            for idx, (img, seg, name, name_with_idx) in enumerate(val_pbar):
                img = img.to("cuda")
                cs = spm(img)
                srcs = td(*cs)
                out_dict = detection_head(srcs)

                coords,_ = find_extreme_coords_v2(seg.squeeze())
                if coords is None:
                    print("No Coord Exists!")
                    coords = torch.tensor([[120, 120, 130, 160, 160, 170]]).type(torch.int)
                coords_center = box_xyzxyz_to_cxcyczwhd(coords) / 255
                coords_center = coords_center.to("cuda").float()
                targets = [{"labels": torch.tensor([1]).repeat(len(coords_center)).to("cuda"), "boxes": coords_center}]

                loss_dict = criterion(out_dict, targets)
                val_loss += sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict).detach().cpu().numpy()
                a += loss_dict["loss_ce"].detach().cpu().numpy()
                b += loss_dict["loss_bbox"].detach().cpu().numpy()
                c += loss_dict["loss_giou"].detach().cpu().numpy()

            val_loss /= len(val_data)
            a /= len(val_data)
            b /= len(val_data)
            c /= len(val_data)
            dd["val_loss_ce"].append(a)
            dd["val_loss_bbox"].append(b)
            dd["val_loss_giou"].append(c)
            logger.info(f"Epoch: {epoch+1}, Avg Val Loss: {val_loss}, loss_ce: {a}, loss_bbox: {b}, loss_giou: {c}")

    # 創建一個圖形對象
    fig, ax = plt.subplots()

    # 遍歷字典,為每個鍵值繪製一條線
    for key, values in dd.items():
        ax.plot(values, label=key)

    # 設置圖例
    ax.legend()

    # 設置x軸和y軸標籤
    ax.set_xlabel('epoch')
    ax.set_ylabel('loss')

    # 保存圖像為文件
    plt.savefig('history.png', dpi=300, bbox_inches='tight')
    
if __name__ == "__main__":
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True  # fast training
    main()
