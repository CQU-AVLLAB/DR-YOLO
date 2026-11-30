"""GT-supervised YOLO loss plus separate classification/localization routing."""
import torch
import torch.nn.functional as F
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors

from .boundary import aligned_iou, prefix_boundary, route
from .config import BoundaryConfig


class DualBoundaryLoss(v8DetectionLoss):
    def __init__(self, model):
        super().__init__(model)
        self.config = BoundaryConfig(**model.dr_config)
        self.last_stats = {}

    def decode(self, predictions):
        feats = predictions[1] if isinstance(predictions, tuple) else predictions
        joined = torch.cat([f.view(f.shape[0], self.no, -1) for f in feats], 2)
        dist, scores = joined.split((self.reg_max * 4, self.nc), 1)
        anchors, strides = make_anchors(feats, self.stride, 0.5)
        # Float32 routing/IoU/softmax remains stable under AMP; student casts retain gradients.
        scores = scores.permute(0, 2, 1).contiguous().float()
        dist = dist.permute(0, 2, 1).contiguous().float()
        boxes = self.bbox_decode(anchors.float(), dist) * strides
        return scores, boxes, anchors.float() * strides

    def targets(self, batch, batch_size):
        h, w = batch['img'].shape[-2:]
        raw = torch.cat((batch['batch_idx'].view(-1, 1), batch['cls'].view(-1, 1), batch['bboxes']), 1)
        return self.preprocess(raw, batch_size, torch.tensor([w, h, w, h], device=self.device))

    @torch.no_grad()
    def assign(self, scores, boxes, anchors, targets):
        return self.assigner(scores.sigmoid(), boxes, anchors, targets[..., :1], targets[..., 1:],
                             targets[..., 1:].sum(-1, keepdim=True) > 0)

    def auxiliary(self, predictions, batch):
        cfg = self.config
        scores, boxes, anchors = self.decode(predictions)
        zero = scores.sum() * 0 + boxes.sum() * 0
        stats = dict(objects=0, cls_valid=0, loc_valid=0, cls_weight_sum=0.0, loc_weight_sum=0.0,
                     cls_censored=0, loc_censored=0, cls_observed_boundary=0, loc_observed_boundary=0,
                     gt_conflicts=0)
        targets = self.targets(batch, scores.shape[0])
        if targets.shape[1] == 0:
            return zero, zero, stats
        with torch.no_grad():
            decoded = [self.decode(t) for t in batch['dr_teacher']]
            t0scores, t0boxes, tanchors = decoded[0]
            _, _, _, tfg, tidx = self.assign(t0scores, t0boxes, tanchors, targets)
            _, _, _, sfg, sidx = self.assign(scores.detach(), boxes.detach(), anchors, targets)
            bi, ai = torch.where(tfg)
            if bi.numel() == 0:
                return zero, zero, stats
            gi = tidx[bi, ai]
            n_gt = targets.shape[1]
            key = bi * n_gt + gi
            quality = aligned_iou(t0boxes[bi, ai], targets[bi, gi, 1:])
            maxima = torch.full((scores.shape[0] * n_gt,), -1.0, device=scores.device)
            maxima.scatter_reduce_(0, key, quality, reduce='amax', include_self=True)
            candidate = torch.where(quality == maxima[key], ai, torch.full_like(ai, scores.shape[1]))
            representative = torch.full_like(maxima, scores.shape[1], dtype=torch.long)
            representative.scatter_reduce_(0, key, candidate, reduce='amin', include_self=True)
            present = torch.where(representative < scores.shape[1])[0]
            bi, gi = present // n_gt, present % n_gt
            ai = representative[present]
            classes = targets[bi, gi, 0].long()
            truth = targets[bi, gi, 1:]
            teacher_logits = torch.stack([t[0][bi, ai] for t in decoded])
            teacher_boxes = torch.stack([t[1][bi, ai] for t in decoded])
            probabilities = teacher_logits.sigmoid()
            own = probabilities.gather(-1, classes[None, :, None].expand(len(decoded), -1, 1)).squeeze(-1)
            others = probabilities.clone()
            others.scatter_(-1, classes[None, :, None].expand(len(decoded), -1, 1), -1)
            margins = own - others.amax(-1)
            ious = aligned_iou(teacher_boxes, truth[None])
            cls_ok = (margins >= cfg.class_margin) & (margins[0:1] - margins <= cfg.class_drop)
            loc_ok = (ious >= cfg.localization_iou) & (ious[0:1] - ious <= cfg.localization_drop)
            bc, bl = prefix_boundary(cls_ok), prefix_boundary(loc_ok)
            k = batch['dr_level']
            rc, wc, vc = route(bc, k, cfg)
            rl, wl, vl = route(bl, k, cfg)
            same_gt = sfg[bi, ai] & (sidx[bi, ai] == gi)
            vc, vl = vc & same_gt, vl & same_gt
            wc, wl = wc * vc, wl * vl
            obj = torch.arange(len(ai), device=ai.device)
            cls_reference = teacher_logits[rc, obj].sigmoid().detach()
            loc_reference = teacher_boxes[rl, obj].detach()
            stats.update(objects=len(ai), cls_valid=int(vc.sum()), loc_valid=int(vl.sum()),
                         cls_weight_sum=float(wc.sum()), loc_weight_sum=float(wl.sum()),
                         cls_censored=int((bc == len(decoded) - 1).sum()),
                         loc_censored=int((bl == len(decoded) - 1).sum()),
                         cls_observed_boundary=int(((bc >= 0) & (bc < len(decoded) - 1)).sum()),
                         loc_observed_boundary=int(((bl >= 0) & (bl < len(decoded) - 1)).sum()),
                         gt_conflicts=int((~same_gt).sum()))
        selected_scores, selected_boxes = scores[bi, ai], boxes[bi, ai]
        if batch.get('dr_verify_grad', False) and torch.is_grad_enabled():
            selected_scores.register_hook(lambda grad: stats.update(aux_cls_logit_grad_l1=float(grad.detach().abs().sum())))
            selected_boxes.register_hook(lambda grad: stats.update(aux_loc_box_grad_l1=float(grad.detach().abs().sum())))
        cls_per_object = F.binary_cross_entropy_with_logits(selected_scores, cls_reference, reduction='none').mean(-1)
        loc_per_object = 1 - aligned_iou(selected_boxes, loc_reference)
        # Count-normalized, NOT divided by weight sum: reliability keeps its absolute strength.
        cls_loss = (wc * cls_per_object).sum() / vc.sum().clamp_min(1)
        loc_loss = (wl * loc_per_object).sum() / vl.sum().clamp_min(1)
        return cls_loss, loc_loss, stats

    def __call__(self, predictions, batch):
        base, items = super().__call__(predictions, batch)
        zero = base.sum() * 0
        cls_aux, loc_aux = zero, zero
        self.last_stats = {}
        if 'dr_teacher' in batch:
            cls_aux, loc_aux, self.last_stats = self.auxiliary(predictions, batch)
            scale = batch['dr_ramp']
            cls_aux = cls_aux * self.config.lambda_cls * scale
            loc_aux = loc_aux * self.config.lambda_loc * scale
        extras = torch.stack((cls_aux, loc_aux))
        if not torch.isfinite(extras).all():
            raise FloatingPointError('Non-finite dual-boundary auxiliary loss')
        self.last_stats.update(aux_cls=float(cls_aux.detach()), aux_loc=float(loc_aux.detach()))
        return torch.cat((base, extras * batch['img'].shape[0])), torch.cat((items, extras.detach()))
