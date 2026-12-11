"""OBB alignment: rotated-box NMS decoding and ProbIoU matching."""

from .common import greedy_match

PRIMARY_METRIC_KEY = "metrics/mAP50-95(B)"


def decode_predictions(model_output, *, conf_thres, iou_thres, nc):
    from ultralytics.utils.nms import non_max_suppression

    return [
        det.cpu()
        for det in non_max_suppression(
            model_output[0],
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            nc=nc,
            rotated=True,
        )
    ]


def match_predictions(teacher, student, iou_threshold):
    """Match rotated-box detections shaped (N, 7) with [cx, cy, w, h, conf, cls, angle]."""
    import numpy as np
    import torch
    from ultralytics.utils.metrics import batch_probiou

    t_scores = teacher[:, 4].cpu().numpy()
    s_scores = student[:, 4].cpu().numpy()
    t_cls = teacher[:, 5].cpu().numpy().astype(int)
    s_cls = student[:, 5].cpu().numpy().astype(int)
    if len(teacher) and len(student):
        t_rbox = torch.cat((teacher[:, :4], teacher[:, 6:7]), dim=1)
        s_rbox = torch.cat((student[:, :4], student[:, 6:7]), dim=1)
        iou = batch_probiou(t_rbox, s_rbox)
        iou[teacher[:, 5:6] != student[:, 5].unsqueeze(0)] = 0
        iou_matrix = iou.cpu().numpy()
    else:
        iou_matrix = np.zeros((len(teacher), len(student)), dtype=np.float32)
    return greedy_match(t_scores, s_scores, t_cls, s_cls, iou_matrix, iou_threshold)
