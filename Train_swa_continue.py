 

"""
Train_swa_continue.py -- proper within-run SWA continuation for Exp.16 (PVTv2-b3).

The free/coarse SWA already tried (averaging the existing Net_epoch_80/160/240/best) barely
moved anything, unlike Phase 4's version of the same trick (NC4K F-beta-w +0.027). Diagnosis:
Exp.16's best epoch was 73, so epoch 80/160/240 are all sampled from a long NOISY PLATEAU
*after* the peak, not a stable basin the way Phase 4's checkpoints were -- averaging noise
doesn't confer the same benefit as averaging solutions already in the same basin.

This does textbook SWA instead: resume from the actual best checkpoint (Net_epoch_best.pth,
which is the EMA TEACHER's weights -- val() in the original Train.py evaluates and saves
`teacher_model`, while the periodic Net_epoch_N.pth saves the raw STUDENT -- confirmed by
reading Train.py directly, not assumed), train a further --swa_epochs at a small CONSTANT lr
(no cosine restart, no backbone freeze -- both already fully fine-tuned), and save a STUDENT
checkpoint every --swa_save_every epochs so all saved points come from one continuous,
low-lr trajectory in the same basin, the actual precondition for SWA to work.

Student and teacher are both initialized from Net_epoch_best.pth (the true known-best
solution) so they start identical -- avoids the mismatch of resuming the student mid-EMA
against a teacher that never saw this checkpoint.
"""
import os
import copy
import torch
import torch.nn.functional as F
import numpy as np
from datetime import datetime
from torchvision.utils import make_grid

from custom_arch_pvt import CustomSAMRNetPVT
from utils.data_val import test_dataset, get_loader_scribble_conf
from utils.utils import clip_gradient, get_coef, cal_ual
from spa_losses import build_tier_masks_gpu, masked_bce_iou, compute_boundary_band, masked_boundary_loss, make_strong_aug, update_teacher, phase4_consistency_weight
from tensorboardX import SummaryWriter
import logging
import torch.backends.cudnn as cudnn


def train(train_loader, model, teacher_model, optimizer, epoch, save_path, writer, opt):
    global step
    model.train()
    loss_all = 0
    epoch_step = 0
    for i, (images, gts, scribble, gt_smalls, conf) in enumerate(train_loader, start=1):
        optimizer.zero_grad()
        images = images.cuda(device=device_ids[0])
        gts = gts.cuda(device=device_ids[0])
        scribble = scribble.cuda(device=device_ids[0])
        gt_smalls = gt_smalls.cuda(device=device_ids[0])
        conf = conf.cuda(device=device_ids[0]).unsqueeze(1)

        images_strong = make_strong_aug(images)
        preds = model(images_strong)
        ual_coef = get_coef(iter_percentage=i / total_step, method='cos')
        ual_loss = cal_ual(seg_logits=preds[4], seg_gts=gts)
        ual_loss *= ual_coef

        with torch.no_grad():
            teacher_preds = teacher_model(images)
            teacher_target = torch.sigmoid(teacher_preds[4])
        student_prob = torch.sigmoid(preds[4])
        consistency_loss = F.mse_loss(student_prob, teacher_target)
        cw = phase4_consistency_weight(
            epoch, opt.consistency_start_epoch, opt.consistency_ramp_end_epoch, opt.consistency_weight_max)
        loss_consistency = cw * consistency_loss

        M_scribble, scribble_label, M_pseudo = build_tier_masks_gpu(
            scribble, dilate_radius=opt.anchor_dilate_radius)
        pseudo_weight = M_pseudo * conf

        def _anchor(pred):
            return masked_bce_iou(pred, scribble_label, M_scribble)

        def _pseudo(pred):
            return masked_bce_iou(pred, gts, pseudo_weight)

        loss_anchor = (_anchor(preds[0]) * 0.0625 +
                       _anchor(preds[1]) * 0.125 +
                       _anchor(preds[2]) * 0.25 +
                       _anchor(preds[3]) * 0.5 +
                       _anchor(preds[5]) +
                       _anchor(preds[6][0]) * 0.125 +
                       _anchor(preds[6][1]) * 0.125 +
                       _anchor(preds[6][2]) * 0.125 +
                       _anchor(preds[6][3]) * 0.125 +
                       _anchor(preds[4]))

        loss_pseudo = (_pseudo(preds[0]) * 0.0625 +
                       _pseudo(preds[1]) * 0.125 +
                       _pseudo(preds[2]) * 0.25 +
                       _pseudo(preds[3]) * 0.5 +
                       _pseudo(preds[5]) +
                       _pseudo(preds[6][0]) * 0.125 +
                       _pseudo(preds[6][1]) * 0.125 +
                       _pseudo(preds[6][2]) * 0.125 +
                       _pseudo(preds[6][3]) * 0.125 +
                       _pseudo(preds[4]))

        boundary_band = compute_boundary_band(gts, radius=opt.boundary_band_radius)
        loss_boundary_init = masked_boundary_loss(preds[0], gts, boundary_band) * 0.0625
        loss_boundary_final = masked_boundary_loss(preds[4], gts, boundary_band)
        loss_boundary = opt.lambda2 * (loss_boundary_init + loss_boundary_final)

        loss3 = 2 * ual_loss
        loss = loss_anchor + opt.lambda1 * loss_pseudo + loss3 + loss_boundary + loss_consistency

        loss.backward()
        clip_gradient(optimizer, opt.clip)
        optimizer.step()
        update_teacher(model.module, teacher_model, opt.ema_decay)

        step += 1
        epoch_step += 1
        loss_all += loss.data

        if i % 100 == 0 or i == total_step or i == 1:
            print('{} [SWA-continue] Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Total_loss: {:.4f} LossAnchor: {:.4f} LossPseudo: {:0.4f} LossBoundary: {:.4f} LossConsistency: {:.4f} (w={:.3f})'.
                  format(datetime.now(), epoch, opt.epoch, i, total_step, loss.data, loss_anchor.data, loss_pseudo.data, loss_boundary.data, loss_consistency.data, cw))

    loss_all /= epoch_step
    writer.add_scalar('Loss-epoch', loss_all, global_step=epoch)

    if epoch % opt.swa_save_every == 0:
        os.makedirs(save_path + 'swa_checkpoints/', exist_ok=True)
        torch.save(model.module.state_dict(), save_path + f'swa_checkpoints/student_epoch_{epoch}.pth')
        print(f'  [SWA-continue] saved student checkpoint at epoch {epoch}')


def val(test_loader, model, epoch, save_path, writer):
    global best_mae, best_epoch
    model.eval()
    with torch.no_grad():
        mae_sum = 0
        for i in range(test_loader.size):
            image, gt, name, img_for_post = test_loader.load_data()
            gt = np.asarray(gt, np.float32)
            gt /= (gt.max() + 1e-8)
            image = image.cuda(device=device_ids[0])
            result = model(image)
            res = F.upsample(result[4], size=gt.shape, mode='bilinear', align_corners=False)
            res = res.sigmoid().data.cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            mae_sum += np.sum(np.abs(res - gt)) * 1.0 / (gt.shape[0] * gt.shape[1])
        mae = mae_sum / test_loader.size
        writer.add_scalar('MAE', torch.tensor(mae), global_step=epoch)
        print('[SWA-continue] Epoch: {}, MAE: {}, bestMAE: {}, bestEpoch: {}.'.format(epoch, mae, best_mae, best_epoch))
        if mae < best_mae:
            best_mae = mae
            best_epoch = epoch


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=26, help='total epochs for this continuation run')
    parser.add_argument('--lr', type=float, default=1e-5, help='small constant learning rate for SWA continuation')
    parser.add_argument('--batchsize', type=int, default=10)
    parser.add_argument('--trainsize', type=int, default=384)
    parser.add_argument('--clip', type=float, default=0.5)
    parser.add_argument('--anchor_dilate_radius', type=int, default=3)
    parser.add_argument('--lambda1', type=float, default=1.0)
    parser.add_argument('--boundary_band_radius', type=int, default=8)
    parser.add_argument('--lambda2', type=float, default=5.0)
    parser.add_argument('--ema_decay', type=float, default=0.999)
    parser.add_argument('--consistency_start_epoch', type=int, default=0)
    parser.add_argument('--consistency_ramp_end_epoch', type=int, default=1)
    parser.add_argument('--consistency_weight_max', type=float, default=1.0)
    parser.add_argument('--resume_path', type=str, required=True, help='checkpoint to init both student and teacher from (Net_epoch_best.pth)')
    parser.add_argument('--swa_save_every', type=int, default=5)
    parser.add_argument('--train_root', type=str, required=True)
    parser.add_argument('--val_root', type=str, required=True)
    parser.add_argument('--save_path', type=str, required=True)
    opt = parser.parse_args()

    cudnn.benchmark = True
    device_ids = [0]

    model = torch.nn.DataParallel(
        CustomSAMRNetPVT(pretrained_path=None, channels=128),
        device_ids=device_ids)
    resume_sd = {k.replace('module.', ''): v for k, v in torch.load(opt.resume_path, map_location='cpu').items()}
    model.module.load_state_dict(resume_sd)
    model = model.cuda(device=device_ids[0])
    print(f'[SWA-continue] resumed student from {opt.resume_path}')

    teacher_model = copy.deepcopy(model.module).cuda(device=device_ids[0])
    for _p in teacher_model.parameters():
        _p.requires_grad_(False)
    teacher_model.eval()
    print("[SWA-continue] teacher initialized identical to resumed student")

    # everything trainable -- backbone already fully fine-tuned, no staged freezing needed
    model.module.set_backbone_trainable(True)

    optimizer = torch.optim.Adam(model.parameters(), opt.lr, weight_decay=1e-4)
    # constant lr: no scheduler at all, deliberately (SWA wants a low, stable lr, not a fresh
    # cosine restart back up toward the original peak lr)

    save_path = opt.save_path
    os.makedirs(save_path, exist_ok=True)

    print('load data...')
    train_loader = get_loader_scribble_conf(image_root=opt.train_root + 'Imgs/',
                              gt_root=opt.train_root + 'Combination/',
                              scribble_root=opt.train_root + 'Scribble/',
                              conf_root=opt.train_root + 'Confidence/',
                              batchsize=opt.batchsize,
                              trainsize=opt.trainsize,
                              num_workers=8)

    val_loader = test_dataset(
                    image_root=opt.val_root + 'Imgs/',
                    gt_root=opt.val_root + 'GT/',
                    testsize=opt.trainsize)

    total_step = len(train_loader)

    logging.basicConfig(filename=save_path + 'log.log',
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')

    step = 0
    writer = SummaryWriter(save_path + 'summary')
    best_mae = 1
    best_epoch = 0

    print(f"[SWA-continue] Start: {opt.epoch - 1} epochs @ constant lr={opt.lr}, "
          f"saving student every {opt.swa_save_every} epochs")
    for epoch in range(1, opt.epoch):
        train(train_loader, model, teacher_model, optimizer, epoch, save_path, writer, opt)
        val(val_loader, teacher_model, epoch, save_path, writer)

    print("[SWA-continue] DONE")

