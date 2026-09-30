"""
Phase 0.6 Step 3 checks (printed verbatim):
  identity  -- FT-A / FT-E with beta = 0 reproduce Exp.42's 7 outputs on 20 CAMO test images
  gradient  -- after one training step, beta_k.grad != 0 for every gated stage (FT-A, FT-E)
  isolation -- FT-A: L_rel alone -> gradients only in head parameters; task losses -> zero head grads
"""
import os

import torch
import torch.backends.cudnn as cudnn
from PIL import Image
from torchvision import transforms

from trust_decoder import REPO, build_model, param_groups, SRC_STAGES
from train_ft import build, make_loader, compute_losses, clip_gradient, CLIP, update_teacher, EMA_DECAY
from p05_common import seed_all

device = 'cuda'
cudnn.benchmark = False
cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# ---------------- identity ----------------
print('== Identity check (20 CAMO test images; all 7 outputs vs unmodified Exp.42) ==')
tf = transforms.Compose([transforms.Resize((448, 448)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
img_dir = os.path.join(REPO, 'datasets/CAMO/Test/Imgs')
fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))[:20]
ref = build_model('FT0').to(device).eval()
names = ['preds0', 'preds1(P4)', 'preds2(P3)', 'preds3(P2)', 'preds4(P1)', 'preds5',
         'preds6[0]', 'preds6[1]', 'preds6[2]', 'preds6[3]']


def max_diffs(m):
    per_out = [0.0] * 10
    with torch.no_grad():
        for fn in fnames:
            x = tf(Image.open(os.path.join(img_dir, fn)).convert('RGB')).unsqueeze(0).to(device)
            a, b = ref(x), m(x)
            for j, (u, v) in enumerate(zip(list(a[:6]) + list(a[6]), list(b[:6]) + list(b[6]))):
                per_out[j] = max(per_out[j], float((u - v).abs().max()))
    return max(per_out), per_out


for arm in ['FT-A', 'FT-E']:
    m = build_model(arm).to(device).eval()
    m.decoder.gamma_override = 0.0
    worst, per_out = max_diffs(m)
    print(f"{arm} [debug override gamma == 0]: max|diff| = {worst!r}  "
          + ' '.join(f"{n}={d!r}" for n, d in zip(names, per_out)) + f"  -> {'PASS' if worst == 0.0 else 'FAIL'}")
    m.decoder.gamma_override = None
    worst, per_out = max_diffs(m)
    print(f"{arm} [beta = -4, gamma = sigmoid(-4) = {float(torch.sigmoid(torch.tensor(-4.0))):.6f}]: max|diff| = {worst:.6e}  "
          + ' '.join(f"{n}={d:.3e}" for n, d in zip(names, per_out)))
del ref

# ---------------- gradient + isolation ----------------
cudnn.deterministic = False
for arm in ['FT-A', 'FT-E']:
    seed_all(0)
    model, teacher, opt = build(arm, device)
    model.train()
    loader = make_loader(limit=16, num_workers=2)
    batch = next(iter(loader))
    exp42, betas, heads = param_groups(model.module, arm)

    if arm == 'FT-A':
        print(f'== Isolation check ({arm}, one batch of 8) ==')
        opt.zero_grad(set_to_none=True)
        terms, _ = compute_losses(model, teacher, batch, arm, 1, len(loader), device)
        terms['L_rel'].backward(retain_graph=True)

        def gstat(ps):
            got = [p.grad for p in ps if p.grad is not None]
            return len(got), len(ps), (max(float(g.abs().max()) for g in got) if got else 0.0)
        n, t, mx = gstat(heads)
        print(f"L_rel only: heads params with grad {n}/{t}, max|grad|={mx:.3e}")
        n, t, mx = gstat(exp42)
        print(f"L_rel only: Exp.42 params with grad {n}/{t}, max|grad|={mx:.3e}")
        n, t, mx = gstat(betas)
        print(f"L_rel only: beta params with grad {n}/{t}, max|grad|={mx:.3e}")
        opt.zero_grad(set_to_none=True)
        task = sum(v for k, v in terms.items() if k != 'L_rel')
        task.backward()
        n, t, mx = gstat(heads)
        print(f"task losses only: heads params with grad {n}/{t}, max|grad|={mx:.3e}")
        n, t, mx = gstat(exp42)
        print(f"task losses only: Exp.42 params with grad {n}/{t}, max|grad|={mx:.3e}")
        n, t, mx = gstat(betas)
        print(f"task losses only: beta params with grad {n}/{t}, max|grad|={mx:.3e}")

    print(f'== Gradient check ({arm}, one training step) ==')
    opt.zero_grad(set_to_none=True)
    terms, _ = compute_losses(model, teacher, batch, arm, 1, len(loader), device)
    loss = sum(terms.values())
    loss.backward()
    for k in SRC_STAGES:
        g = model.module.decoder.betas[str(k)].grad
        print(f"{arm} beta_P{k}.grad (before clip) = {float(g):+.6e}  nonzero={float(g) != 0.0}")
    clip_gradient(opt, CLIP)
    opt.step()
    update_teacher(model.module, teacher, EMA_DECAY)
    print(f"{arm} after 1 step: " + ' '.join(
        f"beta_P{k}={float(model.module.decoder.betas[str(k)].detach()):+.6e} gamma_P{k}={float(model.module.decoder.gamma(k).detach()):.6e}"
        for k in SRC_STAGES))
    opt.zero_grad(set_to_none=True)
    terms, _ = compute_losses(model, teacher, batch, arm, 1, len(loader), device)
    sum(terms.values()).backward()
    for k in SRC_STAGES:
        g = model.module.decoder.betas[str(k)].grad
        print(f"{arm} beta_P{k}.grad at step 2 (before clip) = {float(g):+.6e}  nonzero={float(g) != 0.0}")
    del model, teacher, opt
    torch.cuda.empty_cache()
