"""Segmentation alignment: mask-head box NMS decoding and IoU matching."""

from .common import match_box_detections

PRIMARY_METRIC_KEY = "metrics/mAP50-95(M)"


def decode_predictions(model_output, *, conf_thres, iou_thres, nc):
    from ultralytics.utils.nms import non_max_suppression

    return [
        det.cpu()
        for det in non_max_suppression(
            model_output[0][0], conf_thres=conf_thres, iou_thres=iou_thres, nc=nc
        )
    ]


def match_predictions(teacher, student, iou_threshold):
    return match_box_detections(teacher, student, iou_threshold)
