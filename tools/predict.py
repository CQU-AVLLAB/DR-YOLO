"""Visualize predictions using a locally supplied baseline or DR-YOLO checkpoint."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--source', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--project', default=str(ROOT / 'outputs'))
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    from ultralytics import YOLO
    import dr_yolo.trainer  # Register classes used by DR checkpoints.
    destination = Path(args.project) / args.name
    if destination.exists():
        raise FileExistsError(f'Choose a new name to preserve {destination}')
    model = YOLO(str(args.weights.resolve()))
    for _ in model.predict(source=args.source, stream=True, imgsz=args.imgsz,
                           conf=args.conf, iou=args.iou, device=args.device,
                           augment=False, save=True, save_txt=True, save_conf=True,
                           project=args.project, name=args.name, exist_ok=False):
        pass

if __name__ == '__main__':
    main()
