from copy import copy
import json
import torch
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import unwrap_model

from .config import BoundaryConfig
from .degradation import weather_views
from .loss import DualBoundaryLoss


class DRDetectionModel(DetectionModel):
    def init_criterion(self):
        return DualBoundaryLoss(self)


class DualBoundaryTrainer(DetectionTrainer):
    def __init__(self, *args, dr_config=None, verify_gradients=False, **kwargs):
        self.dr_config = dr_config or BoundaryConfig()
        self.verify_gradients = verify_gradients
        self.dr_batches = 0
        self.dr_optimizer_steps = 0
        super().__init__(*args, **kwargs)
        if self.world_size > 1:
            raise NotImplementedError('The verified MVP is single-GPU only')
        (self.save_dir / 'boundary_config.json').write_text(json.dumps(self.dr_config.to_dict(), indent=2))
        self.add_callback('on_train_batch_end', self.log_boundary)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = DRDetectionModel(cfg, nc=self.data['nc'], ch=self.data['channels'], verbose=verbose)
        model.dr_config = self.dr_config.to_dict()
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        self.loss_names = ('box_loss', 'cls_loss', 'dfl_loss', 'boundary_cls', 'boundary_loc')
        return DetectionValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        views, kind = weather_views(batch['img'], self.dr_config.severities)
        level = int(torch.randint(1, len(views), ()).item())
        ramp = self.dr_config.ramp(self.epoch)
        if ramp > 0 and (self.dr_config.lambda_cls > 0 or self.dr_config.lambda_loc > 0):
            # Existing EMA is both the stop-gradient teacher and checkpoint selection model.
            teacher = self.ema.ema
            teacher.eval()
            with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=bool(self.amp)):
                batch['dr_teacher'] = [teacher(view) for view in views]
            batch['dr_level'], batch['dr_ramp'] = level, ramp
            batch['dr_verify_grad'] = self.verify_gradients
            if self.verify_gradients:
                assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
                assert all(not feature.requires_grad for output in batch['dr_teacher'] for feature in output[1])
        batch['img'] = views[level]
        self.dr_batches += 1
        self.current_weather = kind
        self.current_level = level
        return batch

    def optimizer_step(self):
        # Only EMA weights/buffers are updated; teacher predictions never retain a graph.
        self.ema.decay = lambda _: self.dr_config.ema_decay
        super().optimizer_step()
        self.dr_optimizer_steps += 1

    def log_boundary(self, trainer):
        criterion = getattr(unwrap_model(self.model), 'criterion', None)
        if criterion is None:
            return
        row = dict(epoch=self.epoch, batch=self.dr_batches, optimizer_steps=self.dr_optimizer_steps,
                   weather=self.current_weather, student_level=self.current_level,
                   ramp=self.dr_config.ramp(self.epoch), **criterion.last_stats)
        with (self.save_dir / 'boundary_trace.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
