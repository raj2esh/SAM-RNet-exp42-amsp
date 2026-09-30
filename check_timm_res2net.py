import timm
import torch

print("=== timm res2net model variants available ===")
names = [n for n in timm.list_models() if "res2net" in n.lower()]
for n in names:
    print(n)

print("\n=== testing res2net50_26w_4s features_only output shapes ===")
try:
    m = timm.create_model("res2net50_26w_4s", pretrained=False, features_only=True)
    m.eval()
    x = torch.randn(1, 3, 384, 384)
    with torch.no_grad():
        feats = m(x)
    for i, f in enumerate(feats):
        print(f"  [{i}] shape={tuple(f.shape)}")
except Exception as e:
    print("FAILED:", repr(e))

print("\n=== testing res2net50d (v1b-style deep-stem variant) if present ===")
for cand in ["res2net50d", "res2net50_v1b_26w_4s", "res2net50t_26w_4s"]:
    try:
        m = timm.create_model(cand, pretrained=False, features_only=True)
        m.eval()
        x = torch.randn(1, 3, 384, 384)
        with torch.no_grad():
            feats = m(x)
        print(f"{cand} OK:")
        for i, f in enumerate(feats):
            print(f"  [{i}] shape={tuple(f.shape)}")
    except Exception as e:
        print(f"{cand} FAILED:", repr(e))
