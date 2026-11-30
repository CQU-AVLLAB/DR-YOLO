from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BoundaryConfig:
    severities: tuple = (0.0, 0.35, 0.70)
    class_margin: float = 0.05
    class_drop: float = 0.15
    localization_iou: float = 0.50
    localization_drop: float = 0.15
    lambda_cls: float = 0.25
    lambda_loc: float = 0.50
    boundary_sigma: float = 1.0
    censored_weight: float = 0.10
    warmup_epochs: int = 3
    ramp_epochs: int = 5
    ema_decay: float = 0.999
    reference_mode: str = 'nearest'  # ablation: original
    boundary_weighting: bool = True

    def __post_init__(self):
        if len(self.severities) != 3 or self.severities[0] != 0 or not all(
            a < b for a, b in zip(self.severities, self.severities[1:])
        ):
            raise ValueError('This MVP requires s0=0 < s1 < s2')
        if self.reference_mode not in ('nearest', 'original'):
            raise ValueError('reference_mode must be nearest or original')
        if self.boundary_sigma <= 0 or not 0 <= self.censored_weight <= 1:
            raise ValueError('Invalid boundary weights')
        if self.warmup_epochs < 0 or self.ramp_epochs < 1 or not 0 <= self.ema_decay < 1:
            raise ValueError('Invalid schedule')
        if self.lambda_cls < 0 or self.lambda_loc < 0 or self.severities[-1] > 1:
            raise ValueError('Invalid loss gains or severity')

    def to_dict(self):
        return asdict(self)

    def ramp(self, epoch):
        return max(0.0, min(1.0, (epoch - self.warmup_epochs + 1) / self.ramp_epochs))
