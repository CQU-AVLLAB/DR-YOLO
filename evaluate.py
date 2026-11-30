"""Explicit final official validation or tiny execution check for a saved DR model."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLBACKEND', 'Agg')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--name', required=True)
    parser.add_argument('--data', type=Path, help='Dataset YAML; overrides the bundled legacy example')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.001)
    parser.add_argument('--iou', type=float, default=0.7)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    (ROOT / 'reports').mkdir(exist_ok=True)
    data = args.data.resolve() if args.data else ROOT / 'configs' / ('bdd100k_smoke.yaml' if args.smoke else 'bdd100k_legacy_officialval.yaml')
    from ultralytics import YOLO
    import dr_yolo.trainer  # custom checkpoint class must be importable
    out = ROOT / 'runs' / args.name
    if out.exists():
        raise FileExistsError(out)
    model = YOLO(str(args.weights.resolve()))
    metrics = model.val(data=str(data),
                        imgsz=args.imgsz, batch=args.batch, device=args.device, workers=2 if args.smoke else args.workers,
                        conf=args.conf, iou=args.iou, max_det=300, half=False, augment=False,
                        save_json=True, plots=True, project=str(ROOT/'runs'), name=args.name)
    observed_ap = {int(c): float(ap) for c, ap in zip(metrics.box.ap_class_index, metrics.box.ap)}
    report = dict(checkpoint=str(args.weights.resolve()), smoke=args.smoke,
                  data_yaml=str(data), inference=dict(imgsz=args.imgsz, conf=args.conf, iou=args.iou, augment=False),
                  split='tiny execution check' if args.smoke else 'validation split defined in dataset YAML',
                  metrics=metrics.results_dict,
                  per_class_ap50_95={model.names[i]: observed_ap.get(i) for i in range(len(model.names))},
                  absent_class_ap_note='null means no evaluable GT of this class; never substitute mean AP',
                  speed_ms=metrics.speed)
    (ROOT/'reports'/f'{args.name}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
