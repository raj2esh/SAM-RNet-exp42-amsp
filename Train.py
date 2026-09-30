import os
import copy
import torch
import torch.nn.functional as F
import numpy as np
from datetime import datetime
from torchvision.utils import make_grid

from lib.Network_ResNet50 import *
from custom_arch_pvt import CustomSAMRNetPVT
# from lib.NetWork_Res2Net50 import *
# from lib.Network_PVT import *

from utils.data_val import get_loader_noEdge, test_dataset, get_loader_noEdge_3326, get_loader_scribble_noEdge, get_loader_scribble_noEdge_3326, get_loader_scribble_conf
from utils.utils import clip_gradient, adjust_lr, get_coef, cal_ual
from spa_losses import build_tier_masks_gpu, masked_bce_iou, compute_boundary_band, masked_boundary_loss, make_strong_aug, update_teacher, phase4_consistency_weight


def boundary_density_weight(mask):
    """Exp.26: the paper's own eq.6 boundary-density weight omega = 1 + 5*|avgpool(M)-M|
    (identical formula already used inline in structure_loss, extracted standalone here).
    Applied to the pseudo-label term only (the term analogous to the paper's mask-supervised
    L_g), which uses `gts` (the fused SAM/relabel pseudo-mask) as M -- the anchor term (direct
    scribble supervision) is this investigation's own addition beyond the paper's loss and is
    left unchanged. Dropped when Exp.13 built the Two-Tier Confidence Loss in favor of
    tier/confidence weighting alone; never reinstated since -- see experiment_wscod.md,
    Phase 2's own note that this was 'a real loss of raw supervision density.'"""
    return 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
from tensorboardX import SummaryWriter
import logging
import torch.backends.cudnn as cudnn
from torch import optim
from losses.cross_entropy_loss import partial_cross_entropy


def structure_loss(pred, mask):
    """
    loss function (ref: F3Net-AAAI-2020)
    """
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    
    
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def weighted_structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)

    # mask2 means whether to select this point.
    mask1 = mask.cpu()
    # mask_mask = np.where((mask1[...,:]>=0.34) & (mask1[...,:]<=0.67),0,1)
    mask2 = np.where((mask1[:] > 0.3) & (mask1[:] < 0.7), 0, 1)
    # mask1[:, :, mask2] = 0
    mask2 = torch.tensor(mask2).cuda(device=device_ids[0])
    
    
    wbce = F.binary_cross_entropy_with_logits(pred, mask, mask2, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit *mask2).sum(dim=(2, 3))
    union = ((pred + mask) * weit*mask2).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def dice_loss(predict, target):
    smooth = 1
    p = 2
    valid_mask = torch.ones_like(target)
    predict = predict.contiguous().view(predict.shape[0], -1)
    target = target.contiguous().view(target.shape[0], -1)
    valid_mask = valid_mask.contiguous().view(valid_mask.shape[0], -1)
    num = torch.sum(torch.mul(predict, target) * valid_mask, dim=1) * 2 + smooth
    den = torch.sum((predict.pow(p) + target.pow(p)) * valid_mask, dim=1) + smooth
    loss = 1 - num / den
    return loss.mean()


# def train(train_loader, model, optimizer, epoch, save_path, writer):
#     """
#     train function
#     """
#     global step
#     model.train()
#     loss_all = 0
#     epoch_step = 0
#     try:
#         for i, (images, gts, scribble, gt_smalls) in enumerate(train_loader, start=1):
#             optimizer.zero_grad()
#             images = images.cuda(device=device_ids[0])
#             gts = gts.cuda(device=device_ids[0])
#             scribble = scribble.cuda(device=device_ids[0])
#             # edges = edges.cuda(device=device_ids[0])
#             gt_smalls = gt_smalls.cuda(device=device_ids[0])
#
#             preds = model(images)
#
#             # ual loss
#             ual_coef = get_coef(iter_percentage=i/total_step, method='cos')
#             ual_loss = cal_ual(seg_logits=preds[4], seg_gts=gts)
#             ual_loss *= ual_coef
#
#             # structure loss w/o weighted
#             if opt.lossmanner == 'NoWeighted':
#
#                 loss_init = structure_loss(preds[0], gts)*0.0625
#                 loss_body = structure_loss(preds[1], gts)*0.125 + structure_loss(preds[2], gts)*0.25 + \
#                             structure_loss(preds[3], gts)*0.5 + structure_loss(preds[5], gts)*1
#                 loss_final = structure_loss(preds[4], gts)
#
#             if opt.lossmanner == 'Weighted':
#                 # weighted sturcture loss
#
#                 loss_init = weighted_structure_loss(preds[0], gts)*0.0625
#                 loss_body = weighted_structure_loss(preds[1], gts)*0.125 + weighted_structure_loss(preds[2], gts)*0.25 +\
#                             weighted_structure_loss(preds[3], gts)*0.5 + weighted_structure_loss(preds[5], gts)*1
#                 loss_final = weighted_structure_loss(preds[4], gts)
#
#             if not (bool(opt.lossmanner == 'NoWeighted') | bool(opt.lossmanner == 'Weighted')):
#                 print("Please provide a valid key words for --lossmanner, i.e., 'NoWeighted' or 'Weighted'.")
#
#
#             # PCE loss
#             loss_init1 = partial_cross_entropy(preds[0], scribble.unsqueeze(1))*0.0625
#             loss_body1 = partial_cross_entropy(preds[1], scribble.unsqueeze(1))*0.125 + partial_cross_entropy(preds[2], scribble.unsqueeze(1))*0.25 + \
#                         partial_cross_entropy(preds[3], scribble.unsqueeze(1))*0.5 + partial_cross_entropy(preds[5], scribble.unsqueeze(1))*1
#             loss_final1 = partial_cross_entropy(preds[4], scribble.unsqueeze(1))
#
#             loss1 = loss_init + loss_body + loss_final
#             loss2 = loss_init1 + loss_body1 + loss_final1
#             loss3 = 2*ual_loss
#             loss = loss1 + 3*loss2 + loss3
#
#             loss.backward()
#             clip_gradient(optimizer, opt.clip)
#             optimizer.step()
#
#             step += 1
#             epoch_step += 1
#             loss_all += loss.data
#
#             # 20 iters 1 record
#             if i % 20 == 0 or i == total_step or i == 1:
#                 print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Total_loss: {:.4f} Loss1: {:.4f} Loss2: {:0.4f}'.
#                       format(datetime.now(), epoch, opt.epoch, i, total_step, loss.data, loss1.data, loss2.data))
#                 logging.info(
#                     '[Train Info]:Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Total_loss: {:.4f} Loss1: {:.4f} Loss2: {:0.4f}'.
#                         format(epoch, opt.epoch, i, total_step, loss.data, loss1.data, loss2.data)) #弱监督，没有edge
#                 # TensorboardX-Loss
#                 writer.add_scalars('Loss_Statistics',
#                                    {'Loss_anchor': loss_anchor.data, 'Loss_pseudo': loss_pseudo.data, 'Loss_total': loss.data},
#                                    global_step=step)
#
#                 # TensorboardX-Training Data
#                 grid_image = make_grid(images[0].clone().cpu().data, 1, normalize=True)
#                 writer.add_image('RGB', grid_image, step)
#                 grid_image = make_grid(gts[0].clone().cpu().data, 1, normalize=True)
#                 writer.add_image('GT', grid_image, step)
#                 grid_image = make_grid(scribble[0].clone().cpu().data, 1, normalize=True)
#                 writer.add_image('scribble', grid_image, step)
#
#                 # grid_image = make_grid(edges[0].clone().cpu().data, 1, normalize=True)
#                 # writer.add_image('Edge', grid_image, step)
#
#                 # TensorboardX-Outputs
#                 res = preds[0][0].clone()
#                 res = res.sigmoid().data.cpu().numpy().squeeze()
#                 res = (res - res.min()) / (res.max() - res.min() + 1e-8)
#                 writer.add_image('Pred_init', torch.tensor(res), step, dataformats='HW')
#
#                 res = preds[4][0].clone()
#                 res = res.sigmoid().data.cpu().numpy().squeeze()
#                 res = (res - res.min()) / (res.max() - res.min() + 1e-8)
#                 writer.add_image('Pred_final', torch.tensor(res), step, dataformats='HW')
#
#         loss_all /= epoch_step #求average loss
#         logging.info('[Train Info]: Epoch [{:03d}/{:03d}], Loss_AVG: {:.4f}'.format(epoch, opt.epoch, loss_all))
#         writer.add_scalar('Loss-epoch', loss_all, global_step=epoch)
#         if epoch % 80 == 0:
#             torch.save(model.state_dict(), save_path + 'Net_epoch_{}.pth'.format(epoch))
#     except KeyboardInterrupt:
#         print('Keyboard Interrupt: save model and exit.')
#         if not os.path.exists(save_path):
#             os.makedirs(save_path)
#         torch.save(model.state_dict(), save_path + 'Net_epoch_{}.pth'.format(epoch + 1))
#         print('Save checkpoints successfully!')
#         raise


def train(train_loader, model, teacher_model, optimizer, epoch, save_path, writer):
    """
    train function -- SPA-Net Phase 4: adds Mean Teacher consistency loss (lambda3, linear
    ramp 0 -> 1.0 over epochs 40-80) on top of Phase 3's L_anchor + lambda1*L_pseudo +
    lambda2*L_boundary. Student now forwards on a strongly-augmented view for ALL losses;
    the teacher (EMA of student) forwards on the plain (weakly-augmented-by-the-dataset)
    view to produce the consistency target only.
    """
    global step
    model.train()
    loss_all = 0
    epoch_step = 0
    try:
        for i, (images, gts, scribble, gt_smalls, conf) in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            images = images.cuda(device=device_ids[0])
            gts = gts.cuda(device=device_ids[0])
            scribble = scribble.cuda(device=device_ids[0])
            gt_smalls = gt_smalls.cuda(device=device_ids[0])
            conf = conf.cuda(device=device_ids[0]).unsqueeze(1)

            images_strong = make_strong_aug(images)
            preds = model(images_strong)
            # ual loss
            ual_coef = get_coef(iter_percentage=i / total_step, method='cos')
            ual_loss = cal_ual(seg_logits=preds[4], seg_gts=gts)
            ual_loss *= ual_coef

            with torch.no_grad():
                teacher_preds = teacher_model(images)  # weak view -- plain dataset augmentation
                teacher_target = torch.sigmoid(teacher_preds[4])
            student_prob = torch.sigmoid(preds[4])
            consistency_loss = F.mse_loss(student_prob, teacher_target)
            cw = phase4_consistency_weight(
                epoch, opt.consistency_start_epoch, opt.consistency_ramp_end_epoch, opt.consistency_weight_max)
            loss_consistency = cw * consistency_loss

            # --- Two-Tier Confidence Loss ---
            M_scribble, scribble_label, M_pseudo = build_tier_masks_gpu(
                scribble, dilate_radius=opt.anchor_dilate_radius)
            pseudo_weight = M_pseudo * conf * boundary_density_weight(gts)  # Tier 2: non-anchor region, SAM-confidence-weighted, + paper's eq.6 boundary-density weight (Exp.26)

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

            # --- L_boundary: band-restricted Sobel boundary loss (Phase 3) ---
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

            # 20 iters 1 record
            if i % 100 == 0 or i == total_step or i == 1:
                print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Total_loss: {:.4f} LossAnchor: {:.4f} LossPseudo: {:0.4f} LossBoundary: {:.4f} LossConsistency: {:.4f} (w={:.3f})'.
                      format(datetime.now(), epoch, opt.epoch, i, total_step, loss.data, loss_anchor.data, loss_pseudo.data, loss_boundary.data, loss_consistency.data, cw))
                logging.info(
                    '[Train Info]:Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Total_loss: {:.4f} LossAnchor: {:.4f} LossPseudo: {:0.4f} LossBoundary: {:.4f} LossConsistency: {:.4f} (w={:.3f})'.
                    format(epoch, opt.epoch, i, total_step, loss.data, loss_anchor.data, loss_pseudo.data, loss_boundary.data, loss_consistency.data, cw))
                # TensorboardX-Loss
                writer.add_scalars('Loss_Statistics',
                                   {'Loss_anchor': loss_anchor.data, 'Loss_pseudo': loss_pseudo.data, 'Loss_total': loss.data},
                                   global_step=step)
                # TensorboardX-Training Data
                grid_image = make_grid(images[0].clone().cpu().data, 1, normalize=True)
                writer.add_image('RGB', grid_image, step)
                grid_image = make_grid(gts[0].clone().cpu().data, 1, normalize=True)
                writer.add_image('GT', grid_image, step)
                grid_image = make_grid(scribble[0].clone().cpu().data, 1, normalize=True)
                writer.add_image('scribble', grid_image, step)

                # grid_image = make_grid(edges[0].clone().cpu().data, 1, normalize=True)
                # writer.add_image('Edge', grid_image, step)

                # TensorboardX-Outputs
                res = preds[0][0].clone()
                res = res.sigmoid().data.cpu().numpy().squeeze()
                res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                writer.add_image('Pred_init', torch.tensor(res), step, dataformats='HW')

                res = preds[4][0].clone()
                res = res.sigmoid().data.cpu().numpy().squeeze()
                res = (res - res.min()) / (res.max() - res.min() + 1e-8)
                writer.add_image('Pred_final', torch.tensor(res), step, dataformats='HW')

        loss_all /= epoch_step  # 求average loss
        logging.info('[Train Info]: Epoch [{:03d}/{:03d}], Loss_AVG: {:.4f}'.format(epoch, opt.epoch, loss_all))
        writer.add_scalar('Loss-epoch', loss_all, global_step=epoch)
        if epoch % 80 == 0:
            torch.save(model.state_dict(), save_path + 'Net_epoch_{}.pth'.format(epoch))
    except KeyboardInterrupt:
        print('Keyboard Interrupt: save model and exit.')
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        torch.save(model.state_dict(), save_path + 'Net_epoch_{}.pth'.format(epoch + 1))
        print('Save checkpoints successfully!')
        raise








def val(test_loader, model, epoch, save_path, writer):
    """
    validation function
    """
    global best_mae, best_epoch
    model.eval()
    with torch.no_grad():
        mae_sum = 0
        # mae_sum_edge = 0
        for i in range(test_loader.size):
            image, gt,  name, img_for_post = test_loader.load_data()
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
        print('Epoch: {}, MAE: {}, bestMAE: {}, bestEpoch: {}.'.format(epoch, mae, best_mae, best_epoch))
        if epoch == 1:
            best_mae = mae
            best_epoch = 1
        else:
            if mae < best_mae:
                best_mae = mae
                best_epoch = epoch
                torch.save(model.state_dict(), save_path + 'Net_epoch_best.pth')
                print('Save state_dict successfully! Best epoch:{}.'.format(epoch))
        logging.info(
            '[Val Info]:Epoch:{} MAE:{} bestEpoch:{} bestMAE:{}'.format(epoch, mae, best_epoch, best_mae))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=300, help='epoch number')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--batchsize', type=int, default=10, help='training batch size')
    parser.add_argument('--trainsize', type=int, default=384, help='training dataset size')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--lossmanner', type=str, default='NoWeighted')
    parser.add_argument('--anchor_dilate_radius', type=int, default=3, help='dilation radius (px) for the scribble anchor region M_scribble')
    parser.add_argument('--lambda1', type=float, default=1.0, help='weight for L_pseudo (Tier 2) in the Two-Tier Confidence Loss')
    parser.add_argument('--boundary_band_radius', type=int, default=8, help='band width (px) around the pseudo-mask edge for L_boundary')
    parser.add_argument('--lambda2', type=float, default=5.0, help='weight for L_boundary')
    parser.add_argument('--ema_decay', type=float, default=0.999, help='EMA decay for the mean-teacher weights')
    parser.add_argument('--consistency_start_epoch', type=int, default=40, help='epoch before which lambda3 stays 0')
    parser.add_argument('--consistency_ramp_end_epoch', type=int, default=80, help='epoch by which lambda3 linearly reaches its max')
    parser.add_argument('--consistency_weight_max', type=float, default=1.0, help='max weight for L_consistency')
    parser.add_argument('--decay_rate', type=float, default=0.1, help='decay rate of learning rate')
    parser.add_argument('--decay_epoch', type=int, default=80, help='every n epochs decay learning rate')
    parser.add_argument('--load', type=str, default=None, help='train from checkpoints')
    parser.add_argument('--gpu_id', type=str, default='', help='train use gpu')
    parser.add_argument('--train_root', type=str, default='/hy-tmp/C/TrainDataset/',
                        help='the training rgb images root')
    parser.add_argument('--val_root', type=str, default='/hy-tmp/C/TestDataset/CAMO/',
                        help='the test rgb images root')
    parser.add_argument('--save_path', type=str,
                        default='./snap_10_384_迭代/',
                        help='the path to save model and log')
    opt = parser.parse_args()


    if opt.gpu_id == '0':
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        print('USE GPU  0')

    cudnn.benchmark = True
    # build the model
    device_ids = [0]

    #network
    # model = torch.nn.DataParallel(Network_interFA_noSpade_noEdge_ODE_slot_channel4(c  hannels=128), device_ids=device_ids)
    model = torch.nn.DataParallel(
        CustomSAMRNetPVT(pretrained_path='pretrained/pvt_v2_b3.pth', channels=128),
        device_ids=device_ids)
    model = model.cuda(device=device_ids[0])

    teacher_model = copy.deepcopy(model.module).cuda(device=device_ids[0])
    for _p in teacher_model.parameters():
        _p.requires_grad_(False)
    teacher_model.eval()
    print("[mean-teacher] EMA teacher model constructed (frozen copy of student)")

    if opt.load is not None:
        model.load_state_dict(torch.load(opt.load))
        print('load model from ', opt.load)

    optimizer = torch.optim.Adam(model.parameters(), opt.lr, weight_decay=1e-4)

    save_path = opt.save_path
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # load data
    print('load data...')
    '''
    X_COD.txt has 3326 selected images;
    X_SOD.txt has 9162 selected images;
    COD_1P_0.02_2195.txt has 2195 images;
    COD_1P_0.05.txt has 2916 images.
    '''

    """
     Scribble作为SAM的提示，利用SAM生成的伪标签对训练模型进行监督 
    """

    # # image-level selection   有图像筛选
    # train_loader = get_loader_scribble_noEdge_3326(
    #                 image_root   =opt.train_root + 'Imgs/',
    #                 gt_root      ='/data0/hcm/segment-anything-main/Results/MultiPoint_GT_Training/P10/Combination/', #这里修改路径为SAM的分割结果
    #                 scribble_root=opt.train_root + 'Scribble/',
    #                 imgname_root ='/data0/hcm/V6/SelectedImgList/COD_10P_0.03_2936.txt',
    #                 batchsize    =opt.batchsize,
    #                 trainsize    =opt.trainsize,
    #                 num_workers  =8)


    # w/o image selection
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


    # logging
    logging.basicConfig(filename=save_path + 'log.log',
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')

    logging.info("Network-Train")
    logging.info('Config: epoch: {}; lr: {}; batchsize: {}; trainsize: {}; clip: {}; decay_rate: {}; load: {}; '
                 'save_path: {}; decay_epoch: {}'.format(opt.epoch, opt.lr, opt.batchsize, opt.trainsize, opt.clip,
                                                         opt.decay_rate, opt.load, save_path, opt.decay_epoch))

    step = 0
    writer = SummaryWriter(save_path + 'summary')
    best_mae = 1
    best_epoch = 0

    cosine_schedule = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=40, eta_min=1e-6)

    FREEZE_EPOCHS = 25  # freeze pretrained PVT backbone for the first N epochs (staged training)
    model.module.set_backbone_trainable(False)
    print(f"[staged-training] PVT backbone frozen for the first {FREEZE_EPOCHS} epochs")

    print("Start train...")
    for epoch in range(1, opt.epoch):
        if epoch == FREEZE_EPOCHS + 1:
            model.module.set_backbone_trainable(True)
            print(f"[staged-training] epoch {epoch}: PVT backbone unfrozen, joint fine-tuning begins")
            logging.info(f"[staged-training] epoch {epoch}: PVT backbone unfrozen")

        cosine_schedule.step()
        writer.add_scalar('learning_rate', cosine_schedule.get_lr()[0], global_step=epoch)
        logging.info('>>> current lr: {}'.format(cosine_schedule.get_lr()[0]))
        
        train(train_loader, model, teacher_model, optimizer, epoch, save_path, writer)
        
        # if epoch >= 80:
        #     val(val_loader, model, epoch, save_path, writer)

        if epoch >= 20:#每20轮进行一次评估
            val(val_loader, teacher_model, epoch, save_path, writer)  # evaluate the EMA teacher, not the raw student


