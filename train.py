"""Run the independent YOLO11s dual-boundary implementation on WSL2."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True, exist_ok=True)
os.environ.setdefault('WANDB_MODE', 'disabled')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MPLBACKEND', 'Agg')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='64 train / 32 validation images, 2 epochs')
    parser.add_argument('--diagnostic-routing', action='store_true', help='Smoke-only permissive routing to exercise both branches')
    parser.add_argument('--name')
    parser.add_argument('--data', type=Path, help='Ultralytics detection dataset YAML')
    parser.add_argument('--model', type=Path, default=ROOT / 'weights/yolo11s.pt')
    parser.add_argument('--epochs', type=int, help='Training epochs; defaults to 100 (2 for smoke)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--batch', type=int, help='Optional batch override; smoke defaults to 4, formal to 16')
    parser.add_argument('--boundary-config', type=Path, help='JSON thresholds selected on internal calib2k only')
    parser.add_argument('--ablation', choices=['full', 'weather-only', 'cls-only', 'loc-only', 'original-reference', 'uniform-weights'], default='full')
    args = parser.parse_args()
    if args.diagnostic_routing and not args.smoke:
        parser.error('Permissive diagnostic routing is never a formal experiment')
    if args.data:
        args.data = args.data.resolve()
    args.model = args.model.resolve()
    os.chdir(ROOT)
    (ROOT / 'reports').mkdir(exist_ok=True)
    import torch
    import ultralytics
    from ultralytics import settings, YOLO
    from dr_yolo.config import BoundaryConfig
    from dr_yolo.trainer import DualBoundaryTrainer
    assert torch.cuda.is_available(), 'CUDA is required'
    assert ultralytics.__version__ == '8.3.221'
    assert Path(ultralytics.__file__).resolve().is_relative_to(ROOT / 'vendor'), 'Wrong source tree/environment'
    settings.update({'sync': False, 'wandb': False, 'mlflow': False, 'comet': False, 'clearml': False, 'neptune': False, 'hub': False})
    config = BoundaryConfig(**json.loads(args.boundary_config.read_text())) if args.boundary_config else BoundaryConfig()
    if args.smoke:
        config = replace(config, warmup_epochs=0, ramp_epochs=1)
    if args.diagnostic_routing:
        config = replace(config, class_margin=-1.0, class_drop=2.0, localization_iou=0.0, localization_drop=1.0)
    if args.ablation == 'original-reference':
        config = replace(config, reference_mode='original')
    elif args.ablation == 'uniform-weights':
        config = replace(config, boundary_weighting=False)
    elif args.ablation == 'weather-only':
        config = replace(config, lambda_cls=0.0, lambda_loc=0.0)
    elif args.ablation == 'cls-only':
        config = replace(config, lambda_loc=0.0)
    elif args.ablation == 'loc-only':
        config = replace(config, lambda_cls=0.0)
    name = args.name or ('smoke_diagnostic' if args.diagnostic_routing else 'smoke_default' if args.smoke else f'dr_yolo11s_{args.ablation}_seed{args.seed}')
    output = ROOT / 'runs' / name
    if output.exists():
        raise FileExistsError(f'Choose a new --name to preserve the existing run: {output}')
    overrides = dict(
        model=str(args.model),
        data=str(args.data or ROOT / 'configs' / ('bdd100k_smoke.yaml' if args.smoke else 'bdd100k_legacy68k.yaml')),
        epochs=args.epochs if args.epochs is not None else (2 if args.smoke else 100), imgsz=640, batch=args.batch or (4 if args.smoke else 16),
        device=args.device, workers=args.workers if args.workers is not None else (2 if args.smoke else 8), optimizer='SGD', lr0=0.01, lrf=0.01,
        momentum=0.937, weight_decay=0.0005, nbs=64,
        warmup_epochs=0 if args.smoke else 3, warmup_momentum=0.8, warmup_bias_lr=0.1,
        box=7.5, cls=0.5, dfl=1.5, seed=args.seed, deterministic=True, amp=True,
        cache=False, rect=False, multi_scale=False, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        translate=0.1, scale=0.5, degrees=0.0, shear=0.0, perspective=0.0,
        flipud=0.0, fliplr=0.5, mosaic=1.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
        close_mosaic=0 if args.smoke else 10, cos_lr=False, patience=0,
        save=True, save_period=1 if args.smoke else 10, val=True, plots=True,
        project=str(ROOT / 'runs'), name=name, exist_ok=False,
    )
    manifest = dict(smoke=args.smoke, diagnostic_only=args.diagnostic_routing,
                    note='Execution verification' if args.smoke else 'Training run; see recorded dataset and boundary configuration',
                    boundary_config=config.to_dict(), overrides=overrides,
                    data_yaml=overrides['data'],
                    source_commit=subprocess.check_output(['git', '-C', str(ROOT/'vendor/ultralytics'), 'rev-parse', 'HEAD'], text=True).strip(),
                    weight_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                    torch=torch.__version__, ultralytics=ultralytics.__version__,
                    source=str(Path(ultralytics.__file__).resolve()))
    (ROOT/'reports'/f'{name}_manifest.json').write_text(json.dumps(manifest, indent=2))
    trainer = DualBoundaryTrainer(overrides=overrides, dr_config=config, verify_gradients=args.smoke)
    trainer.train()
    trace = [json.loads(line) for line in (output/'boundary_trace.jsonl').read_text().splitlines()]
    report = dict(training_finished=True, epochs=args.epochs if args.epochs is not None else (2 if args.smoke else 100),
                  diagnostic_only=args.diagnostic_routing, batches=len(trace),
                  cls_active_batches=sum(t.get('aux_cls', 0) > 0 for t in trace),
                  loc_active_batches=sum(t.get('aux_loc', 0) > 0 for t in trace),
                  cls_gradient_batches=sum(t.get('aux_cls_logit_grad_l1', 0) > 0 for t in trace),
                  loc_gradient_batches=sum(t.get('aux_loc_box_grad_l1', 0) > 0 for t in trace),
                  all_recorded_gradients_finite=all(math.isfinite(t.get(k, 0)) for t in trace for k in ('aux_cls_logit_grad_l1', 'aux_loc_box_grad_l1')),
                  teacher_updates=trainer.dr_optimizer_steps,
                  max_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
                  best_checkpoint=str(output/'weights/best.pt'), checkpoint_reloaded=False)
    # Fresh YOLO wrapper loads the saved custom class; teacher is NOT serialized as a submodule.
    restored = YOLO(str(output/'weights/best.pt'))
    predictions = restored.predict(source=str(trainer.test_loader.dataset.im_files[0]),
                                   imgsz=640, device=args.device, verbose=False)
    report.update(checkpoint_reloaded=bool(predictions), inference_images=len(predictions),
                  checkpoint_bytes=(output/'weights/best.pt').stat().st_size)
    if args.diagnostic_routing:
        assert report['cls_active_batches'] > 0 and report['loc_active_batches'] > 0, report
    if args.smoke:
        if config.lambda_cls > 0:
            assert report['cls_gradient_batches'] > 0, report
        if config.lambda_loc > 0:
            assert report['loc_gradient_batches'] > 0, report
        assert report['all_recorded_gradients_finite'], report
    (ROOT/'reports'/f'{name}_complete.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
