"""Phase 0.6 picklable per-image metric job (T1 metric set, T5 prediction resizing)."""
import numpy as np
import cv2

from trust_decoder import REPO  # noqa: F401  (puts repo + eval on sys.path via p05_common)
from p05_common import compute_metrics  # noqa: E402  (Sm, wFm, MAE; T5 conversion)
from metrics import Emeasure, Fmeasure  # noqa: E402


def epr_eir(stage_prob, final_prob, gt):
    """analysis/phase0/t4_error_propagation.py:compute_epr_eir at GT resolution."""
    h, w = gt.shape
    gt_b = gt > 128
    s = cv2.resize(stage_prob, (w, h)) >= 0.5
    f = cv2.resize(final_prob, (w, h)) >= 0.5
    s_wrong, f_wrong = s != gt_b, f != gt_b
    s_right = ~s_wrong
    epr = (f_wrong & s_wrong).sum() / s_wrong.sum() if s_wrong.sum() > 0 else 0.0
    eir = (f_wrong & s_right).sum() / s_right.sum() if s_right.sum() > 0 else 0.0
    return float(epr), float(eir)


def metric_job(fname, gt, pred, stage_probs, final_prob):
    out = {'fname': fname}
    out.update(compute_metrics(pred, gt))
    u8 = (np.clip(pred, 0, 1) * 255).astype(np.uint8)
    if u8.shape != gt.shape:
        u8 = cv2.resize(u8, (gt.shape[1], gt.shape[0]))
    em = Emeasure()
    em.step(u8, gt)
    out['Em'] = float(em.get_results()['em']['curve'].mean())
    fm = Fmeasure()
    fm.step(u8, gt)
    curve = np.asarray(fm.changeable_fms[0], dtype=np.float64)
    for name, sp in stage_probs.items():
        e, i = epr_eir(sp, final_prob, gt)
        out[f'{name}_epr'] = e
        out[f'{name}_eir'] = i
    return out, curve
