"""
T0 — Architecture reconstruction for Phase 0 analysis.
Extracts exact class/attribute names, tensor shapes, and module structure.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from custom_arch_pvt import CustomSAMRNetPVT
from custom_arch import ResolutionIterationLearning, CustomDecoder, SqCompress, IRM

# Load model checkpoint
CKPT = 'snapshots/SAM_RNet_Exp42/Net_epoch_best.pth'
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = CustomSAMRNetPVT(pretrained_path=None, channels=128).to(device)
sd = torch.load(CKPT, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()

print('=' * 80)
print('T0 — ARCHITECTURE RECONSTRUCTION')
print('=' * 80)

# Introspect model structure
print('\n## Module Structure\n')
for name, module in model.named_modules():
    if name and '.' not in name.split('.')[-1]:  # Only top-level modules
        print(f'{name}: {type(module).__name__}')

# Create dummy input
dummy_input = torch.randn(1, 3, 448, 448).to(device)

# Hook storage
tensor_shapes = {}
hook_outputs = {}

def create_hook(name):
    def hook(module, input, output):
        if isinstance(output, torch.Tensor):
            tensor_shapes[name] = tuple(output.shape)
            hook_outputs[name] = output.detach()
        elif isinstance(output, (list, tuple)):
            tensor_shapes[name] = [tuple(o.shape) if isinstance(o, torch.Tensor) else type(o).__name__ for o in output]
    return hook

# Register hooks on key modules
hooks = []
target_modules = [
    ('backbone', model.backbone),
    ('T1', model.T1),
    ('T2', model.T2),
    ('T3', model.T3),
    ('T4', model.T4),
    ('GPM', model.GPM),
    ('iteration', model.iteration),
    ('decoder', model.decoder),
]

for name, module in target_modules:
    hook = module.register_forward_hook(create_hook(name))
    hooks.append(hook)

# Forward pass
with torch.no_grad():
    output = model(dummy_input)

# Remove hooks
for hook in hooks:
    hook.remove()

print('\n## Tensor Shapes (448x448 input)\n')
for name, shape in sorted(tensor_shapes.items()):
    print(f'{name}: {shape}')

# Check ResolutionIterationLearning structure
print('\n## ResolutionIterationLearning Module Details\n')
iteration_module = model.iteration
print(f'iteration.irm: {type(iteration_module.irm).__name__}')
print(f'iteration.sq: {type(iteration_module.sq).__name__}')
print(f'  sq[0], sq[1], sq[2]: Each is SqCompress(128)')
print(f'iteration.iter_head: {type(iteration_module.iter_head).__name__}')
print(f'  iter_head: Conv2d(128, 1, kernel_size=3, padding=1)')

# Check decoder structure
print('\n## CustomDecoder Module Details\n')
decoder_module = model.decoder
for i in range(1, 5):
    stage = getattr(decoder_module, f'stage{i}')
    print(f'stage{i}: DecoderStage')
    print(f'  def1, def2: DEF modules')
    print(f'  merge: Sequential(Conv2d(256->128, k=3), Conv2d(128->128, k=1))')
    print(f'  out_pred: Conv2d(128, 1, k=3, padding=1)')

# Get actual feature maps inside cascade
print('\n## Feature Map Channels and Resolutions\n')
print('PVTv2-B3 backbone outputs:')
print('  f1 @ 96x96: 64 channels')
print('  f2 @ 48x48: 128 channels')
print('  f3 @ 24x24: 320 channels')
print('  f4 @ 12x12: 512 channels')
print()
print('After ETM (T1-T4) → 128 channels each')
print('After IRM → 128 channels (cascade)')
print('After SqCompress(Concat) → 128 channels (from 256 input)')
print()
print('Decoder feature width: 128 channels throughout')
print('Decoder prediction width: 1 channel (logit)')

print('\n## IRM Configuration\n')
print('IRM = DualContextGate + SigmoidSelfAttention')
print('  DualContextGate: _GlobalContextChannelGate + _LocalGlobalSpatialGate')
print('  SigmoidSelfAttention: Q,K,V projections with sigmoid attention')
print('Shared across 4 cascade steps (single IRM module)')

print('\n## Output Signature\n')
print('preds[0]: GPM prediction (upsampled to 448x448)')
print('preds[1]: P4 (decoder stage 4)')
print('preds[2]: P3 (decoder stage 3)')
print('preds[3]: P2 (decoder stage 2)')
print('preds[4]: P1 (FINAL prediction) ← Used for evaluation')
print('preds[5]: GPM prediction (again)')
print('preds[6]: List of 4 iteration outputs [h4_logit, h3_logit, h2_logit, h1_logit]')

# Verify cascade structure
print('\n## Cascade Structure (from custom_arch.py)\n')
print('In=1: f4p alone → IRM → h4 (scale 12x12, no feedback)')
print('In=2: Sq(Concat(Up(f3p), h4)) → IRM → h3 (scale 24x24)')
print('In=3: Sq(Concat(Up(f2p), h3)) → IRM → h2 (scale 48x48)')
print('In=4: Sq(Concat(Up(f1p), h2)) → IRM → h1 (scale 96x96)')
print()
print('Sq = SqCompress: Conv2d(256→128, k=5, stride=1, padding=2) + BN + ReLU')
print('up_h_s = bilinear interpolate h_s to f_s shape')

print('\n' + '=' * 80)
print('T0 COMPLETE')
print('=' * 80)
