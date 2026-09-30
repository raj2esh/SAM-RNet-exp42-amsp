import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_arch_pvt import CustomSAMRNetPVT

device = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = os.path.expanduser("~/RJ/SAM-RNet-exp18-res448/snapshots/SAM_RNet_Exp18/Net_epoch_best.pth")
IMG_DIR = os.path.expanduser("~/RJ/SAM-RNet-exp18-res448/datasets/NC4K/Test/Imgs")
INPUT_SIZE = 448
THRESH_LADDER = [0.3, 0.15, 0.05]

model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
sd = torch.load(CKPT, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()
print("checkpoint loaded OK")

img_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def infer_prob(pil_img, out_hw):
    img_t = img_transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        result = model(img_t)
    prob = torch.sigmoid(result[4])
    prob = F.interpolate(prob, size=out_hw, mode='bilinear', align_corners=False)
    return prob.squeeze().cpu().numpy()


# use the worst-50 filenames from the earlier analysis -- exactly the cases this needs to help
test_names = ["1714.png", "172.png", "5070.png", "528.png", "552.png"]

for fname in test_names:
    path = os.path.join(IMG_DIR, fname.replace('.png', '.jpg'))
    if not os.path.exists(path):
        path = os.path.join(IMG_DIR, fname)
    pil_img = Image.open(path).convert("RGB")
    w, h = pil_img.size
    coarse_prob = infer_prob(pil_img, (h, w))

    found_t = None
    bbox = None
    for t in THRESH_LADDER:
        mask = coarse_prob >= t
        if mask.sum() > 0:
            ys, xs = np.where(mask)
            bbox = (ys.min(), ys.max(), xs.min(), xs.max())
            found_t = t
            break

    print(f"{fname}: image_size=({w},{h}), coarse_prob_max={coarse_prob.max():.4f}, "
          f"coarse_prob_mean={coarse_prob.mean():.4f}, bbox_found_at_t={found_t}, bbox={bbox}")
