import timm
m = timm.create_model("res2net50d", pretrained=True, features_only=True)
print("PRETRAINED_DOWNLOAD_OK")
n_params = sum(p.numel() for p in m.parameters())
print("params:", n_params)
