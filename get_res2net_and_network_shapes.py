import sys, os
sys.path.insert(0, ".")
sys.path.insert(0, "lib")
import torch

print("=== Res2Net_v1b.py: class/function signatures ===")
import Res2Net_v1b as r2n
for n in dir(r2n):
    if not n.startswith("_"):
        print(n, "->", type(getattr(r2n, n)))

print("\n=== Res2Net50 forward output shapes ===")
model = r2n.res2net50_v1b_26w_4s(pretrained=False)
model.eval()
x = torch.randn(1, 3, 384, 384)
with torch.no_grad():
    out = model(x)
if isinstance(out, (tuple, list)):
    print(f"Returns {len(out)}-tuple:")
    for i, o in enumerate(out):
        print(f"  [{i}] shape={tuple(o.shape)}")
else:
    print("Returns single tensor, shape:", tuple(out.shape))

print("\n=== Network_ResNet50's shared_encoder forward output shapes (via hook) ===")
import timm
_orig_create_model = timm.create_model
LOCAL_RESNET50 = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet50_ram-a26f946b.pth")
def _patched(model_name, *a, **kw):
    if "resnet50" in str(model_name).lower() and kw.get("pretrained", False):
        kw["pretrained"] = False
        m = _orig_create_model(model_name, *a, **kw)
        sd = torch.load(LOCAL_RESNET50, map_location="cpu", weights_only=True)
        m.load_state_dict(sd, strict=False)
        return m
    return _orig_create_model(model_name, *a, **kw)
timm.create_model = _patched

from lib.Network_ResNet50 import Network_interFA_noSpade_noEdge_ODE_slot_Channel4_Scribble as Net
net = Net(channels=128)
net.eval()
enc = net.shared_encoder
print("shared_encoder type:", type(enc))
with torch.no_grad():
    feats = enc(x)
if isinstance(feats, (tuple, list)):
    print(f"shared_encoder returns {len(feats)}-tuple:")
    for i, f in enumerate(feats):
        print(f"  [{i}] shape={tuple(f.shape)}")
else:
    print("shared_encoder returns single tensor:", tuple(feats.shape))

print("\n=== gcm_interFA.T1-T4 expected input channels (in_channels of first conv) ===")
for name in ["T1", "T2", "T3", "T4"]:
    t = getattr(net.gcm_interFA, name)
    print(name, "->", type(t))
