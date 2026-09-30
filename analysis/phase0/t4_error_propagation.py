"""
T4 — Error Propagation Measurement
Compute EPR and EIR for cascade scales (4,3,2) and decoder stages (P4,P3,P2) relative to P1.
"""
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
from torchvision import transforms
import csv

# Setup paths
repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "eval"))

from custom_arch_pvt import CustomSAMRNetPVT
from metrics import Smeasure, MAE

CKPT = "snapshots/SAM_RNet_Exp42/Net_epoch_best.pth"
INPUT_SIZE = 448
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
sd = torch.load(CKPT, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()

img_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def infer_full(pil_img):
    """Infer all outputs for an image."""
    img_t = img_transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        result = model(img_t)

    # result = (preds0, preds1, preds2, preds3, preds4, preds5, preds6)
    # preds1=P4, preds2=P3, preds3=P2, preds4=P1 (final)
    # preds6 = iteration logits [h4, h3, h2, h1]

    h, w = pil_img.size[1], pil_img.size[0]

    outputs = {}
    outputs['P1_logit'] = torch.sigmoid(result[4]).squeeze().cpu().numpy()
    outputs['P2_logit'] = torch.sigmoid(result[3]).squeeze().cpu().numpy()
    outputs['P3_logit'] = torch.sigmoid(result[2]).squeeze().cpu().numpy()
    outputs['P4_logit'] = torch.sigmoid(result[1]).squeeze().cpu().numpy()

    # Iteration logits at native scales (upsampled from 14x14 storage)
    # For scale-4 (14x14): use iters[0]
    # For scale-3 (28x28): use iters[1] from 14x14 storage, native is 28x28
    # For scale-2 (56x56): use iters[2] from 14x14 storage, native is 56x56
    # For scale-1 (112x112): use iters[3] from 14x14 storage, native is 112x112

    # But in the model output, all are already upsampled to (448, 448)
    # For T4, we want them at their native cascade scales
    # So we need to downsample from (448, 448) back to native scales

    # Cascade native resolutions for input 448x448
    scales_res = {'scale4': (14, 14), 'scale3': (28, 28), 'scale2': (56, 56), 'scale1': (112, 112)}

    iter_logits = result[6]  # List of 4 tensors at (448, 448)
    for i, (scale_name, (sh, sw)) in enumerate(zip(['scale4', 'scale3', 'scale2', 'scale1'], scales_res.values())):
        logit_448 = torch.sigmoid(iter_logits[i]).squeeze().cpu()
        # Downsample from 448 to native scale
        logit_native = F.interpolate(
            logit_448.unsqueeze(0).unsqueeze(0),
            size=(sh, sw),
            mode='bilinear',
            align_corners=False
        ).squeeze().numpy()
        outputs[f'{scale_name}_logit'] = logit_native

    return outputs

def compute_epr_eir(scale_pred_binary, final_pred_binary, gt_binary):
    """Compute EPR and EIR."""
    # EPR = P(final wrong | scale wrong)
    # EIR = P(final wrong | scale right)

    scale_wrong = scale_pred_binary != gt_binary
    scale_right = ~scale_wrong
    final_wrong = final_pred_binary != gt_binary

    if scale_wrong.sum() > 0:
        epr = (final_wrong & scale_wrong).sum() / scale_wrong.sum()
    else:
        epr = 0.0

    if scale_right.sum() > 0:
        eir = (final_wrong & scale_right).sum() / scale_right.sum()
    else:
        eir = 0.0

    return float(epr), float(eir)

def run_dataset(dataset_name):
    """Run T4 on a dataset."""
    print(f"\n{'='*80}")
    print(f"T4 — {dataset_name}")
    print(f"{'='*80}")

    img_dir = f"datasets/{dataset_name}/Test/Imgs"
    gt_dir = f"datasets/{dataset_name}/Test/GT"
    results_dir = f"results/phase0/{dataset_name}"
    os.makedirs(results_dir, exist_ok=True)

    fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print(f"Found {len(fnames)} images")

    # Storage for results
    per_image_results = []
    pixel_aggregates = {
        'P4': {'epr': [], 'eir': []},
        'P3': {'epr': [], 'eir': []},
        'P2': {'epr': [], 'eir': []},
        'scale4': {'epr': [], 'eir': []},
        'scale3': {'epr': [], 'eir': []},
        'scale2': {'epr': [], 'eir': []},
    }

    for i, fname in enumerate(fnames):
        gt_name = fname.replace('.jpg', '.png').replace('.jpeg', '.png')
        gt_path = os.path.join(gt_dir, gt_name)
        img_path = os.path.join(img_dir, fname)

        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        gt_binary = gt > 128

        pil_img = Image.open(img_path).convert("RGB")
        h_orig, w_orig = pil_img.size[1], pil_img.size[0]

        # Infer
        outputs = infer_full(pil_img)

        # Resize all predictions to GT size
        P1_logit = cv2.resize(outputs['P1_logit'], (gt.shape[1], gt.shape[0]))
        P2_logit = cv2.resize(outputs['P2_logit'], (gt.shape[1], gt.shape[0]))
        P3_logit = cv2.resize(outputs['P3_logit'], (gt.shape[1], gt.shape[0]))
        P4_logit = cv2.resize(outputs['P4_logit'], (gt.shape[1], gt.shape[0]))

        P1_binary = P1_logit >= 0.5
        P2_binary = P2_logit >= 0.5
        P3_binary = P3_logit >= 0.5
        P4_binary = P4_logit >= 0.5

        # Scale logits: need to resize from native scales to GT size
        for scale_name, (sh, sw) in [('scale4', (14,14)), ('scale3', (28,28)), ('scale2', (56,56))]:
            scale_logit = cv2.resize(outputs[f'{scale_name}_logit'], (gt.shape[1], gt.shape[0]))
            scale_binary = scale_logit >= 0.5

            epr, eir = compute_epr_eir(scale_binary, P1_binary, gt_binary)
            pixel_aggregates[scale_name]['epr'].append(epr)
            pixel_aggregates[scale_name]['eir'].append(eir)

        # Decoder stages
        for stage_name, stage_binary in [('P4', P4_binary), ('P3', P3_binary), ('P2', P2_binary)]:
            epr, eir = compute_epr_eir(stage_binary, P1_binary, gt_binary)
            pixel_aggregates[stage_name]['epr'].append(epr)
            pixel_aggregates[stage_name]['eir'].append(eir)

        per_image_results.append({
            'fname': fname,
            'P4_epr': pixel_aggregates['P4']['epr'][-1],
            'P4_eir': pixel_aggregates['P4']['eir'][-1],
            'P3_epr': pixel_aggregates['P3']['epr'][-1],
            'P3_eir': pixel_aggregates['P3']['eir'][-1],
            'P2_epr': pixel_aggregates['P2']['epr'][-1],
            'P2_eir': pixel_aggregates['P2']['eir'][-1],
            'scale4_epr': pixel_aggregates['scale4']['epr'][-1],
            'scale4_eir': pixel_aggregates['scale4']['eir'][-1],
            'scale3_epr': pixel_aggregates['scale3']['epr'][-1],
            'scale3_eir': pixel_aggregates['scale3']['eir'][-1],
            'scale2_epr': pixel_aggregates['scale2']['epr'][-1],
            'scale2_eir': pixel_aggregates['scale2']['eir'][-1],
        })

        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(fnames)} processed...")

    # Save per-image results
    csv_path = os.path.join(results_dir, 't4_per_image_epr_eir.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=per_image_results[0].keys())
        writer.writeheader()
        writer.writerows(per_image_results)
    print(f"Per-image results saved to {csv_path}")

    # Print summary
    print(f"\n## Error Propagation Summary\n")
    print(f"{'Scale/Stage':<15} {'Mean EPR':<12} {'Mean EIR':<12} {'Std EPR':<12}")
    print("-" * 60)

    for scale_or_stage in ['scale4', 'scale3', 'scale2', 'P4', 'P3', 'P2']:
        epr_mean = np.mean(pixel_aggregates[scale_or_stage]['epr'])
        eir_mean = np.mean(pixel_aggregates[scale_or_stage]['eir'])
        epr_std = np.std(pixel_aggregates[scale_or_stage]['epr'])
        print(f"{scale_or_stage:<15} {epr_mean:.4f}       {eir_mean:.4f}       {epr_std:.4f}")

if __name__ == '__main__':
    for dataset in ['CAMO', 'COD10K', 'NC4K']:
        run_dataset(dataset)

    print(f"\n{'='*80}")
    print("T4 COMPLETE")
    print(f"{'='*80}")
