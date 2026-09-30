import os
import torch
import torch.nn.functional as F
import numpy as np
import argparse
import cv2

from custom_arch_pvt import CustomSAMRNetPVT
from utils.data_val import test_dataset

parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=384)
parser.add_argument('--pth_path', type=str, required=True)
opt = parser.parse_args()

for _data_name in ['CAMO', 'COD10K', 'NC4K']:
    data_path = './datasets/{}/Test/'.format(_data_name)
    save_path = './results_swa/{}/'.format(_data_name)

    model = CustomSAMRNetPVT(pretrained_path=None, channels=128)
    model.load_state_dict({k.replace('module.', ''): v for k, v in torch.load(opt.pth_path, map_location='cuda:0').items()})
    model.cuda()
    model.eval()

    os.makedirs(save_path, exist_ok=True)
    image_root = '{}/Imgs/'.format(data_path)
    gt_root = '{}/GT/'.format(data_path)
    test_loader = test_dataset(image_root, gt_root, opt.testsize)

    for i in range(test_loader.size):
        image, gt, name, _ = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        with torch.no_grad():
            result = model(image)
        print('> {} - {}'.format(_data_name, name))

        res = F.upsample(result[4], size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        cv2.imwrite(save_path + name, res * 255)
