# DR-YOLO

YOLO11s object detection with separate classification and localization reliability boundaries along synthetic degradation trajectories.

This code release includes the available local implementation, training and evaluation entry points, mechanism tests, and prediction visualization. Model checkpoints, datasets, and training outputs are not included. Server experiment artifacts are separate from this source release; no paper results are bundled or implied by the example dataset configuration.

## Method

Each training image produces original, mild, and strong views with shared geometry and weather randomness. An EMA teacher estimates classification and localization reliability independently. Each task selects its own reliable reference view and auxiliary loss weight. The student retains the detector's ground-truth box, classification, and DFL supervision. Inference runs one detector without the teacher or degradation generator.

See [METHOD.md](METHOD.md) for the implementation equations. Defaults are in [configs/boundary_default.json](configs/boundary_default.json).

## Installation

Use Python 3.10 and a CUDA-enabled PyTorch environment for training. The original environment used PyTorch 2.4.1, torchvision 0.19.1, CUDA 12.1, and Ultralytics 8.3.221. The training entry point requires a GPU and the pinned editable Ultralytics checkout.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python tools/setup_vendor.py
python -m unittest discover -s tests -v
```

On Windows, activate with `.venv\Scripts\activate`; WSL2/Linux is the tested training environment. The setup script fetches upstream commit `e544db43838fd058370cad216bf82a7639f29b35`. `requirements-lock.txt` records the historical environment; start with the installation steps above rather than installing that entire lock file blindly.

## Dataset configuration

Prepare licensed datasets separately in Ultralytics detection format. Supply a dataset YAML with `path`, `train`, `val`, and `names`, and ensure label class IDs match `names`. Dataset preparation and split membership are the user's responsibility.

The bundled `bdd100k_legacy*.yaml` files are **ten-class legacy examples**. Edit `/path/to/BDD100k` and the split paths before using them. They do not encode the manuscript's seven-class server protocol. For any other class set or split, pass its own YAML explicitly; do not relabel the legacy configuration as a seven-class experiment.

## Training

Provide an initialization checkpoint locally, for example `weights/yolo11s.pt`.

```bash
python train.py --data /path/to/data.yaml --model /path/to/yolo11s.pt --epochs 100 --batch 16 --seed 42 --name dr_yolo_seed42
```

For an execution check, provide a YAML with small training and validation subsets:

```bash
python train.py --smoke --data /path/to/smoke.yaml --model /path/to/yolo11s.pt --name smoke_check
```

`--boundary-config` accepts a JSON configuration. Available `--ablation` choices are `full`, `weather-only`, `cls-only`, `loc-only`, `original-reference`, and `uniform-weights`. Here `cls-only` and `loc-only` enable only one auxiliary task loss; they do not implement the manuscript controls that force a single task boundary onto both tasks. `original-reference` keeps the masks and fixes the teacher reference to the original view. Other manuscript controls are not claimed by these options.

The implementation supports single-GPU training. Existing run directories are preserved; use a new `--name` for each run. Checkpoints are written under `runs/<name>/weights/` and excluded from Git.

## Evaluation

Pass the evaluation dataset and inference settings explicitly:

```bash
python evaluate.py --weights /path/to/best.pt --data /path/to/validation.yaml --name validation --imgsz 640 --conf 0.25 --iou 0.45 --batch 16 --device 0
```

The historical evaluator defaults are confidence 0.001 and NMS IoU 0.70; the command above overrides them. Its output describes the split in the supplied YAML. Use identical class mappings, splits, and inference settings for comparisons. This entry point evaluates the images supplied in the YAML; it does not automatically synthesize weather or average weather subsets.

## Visualization

```bash
python tools/predict.py --weights /path/to/yolo11s_best.pt --source /path/to/images --name baseline
python tools/predict.py --weights /path/to/dr_yolo_best.pt --source /path/to/images --name dr_yolo
```

Both commands use a single forward pass with 640 input, confidence 0.25, and NMS IoU 0.45. Annotated images and prediction labels are saved under `outputs/`. Use the same source images and thresholds for paired comparisons.

## Source layout

| Path | Purpose |
| --- | --- |
| `dr_yolo/boundary.py` | Reliable prefixes, reference routing, and censoring |
| `dr_yolo/degradation.py` | Haze, rain, and low-light trajectories |
| `dr_yolo/loss.py` | Ground-truth and task-specific consistency losses |
| `dr_yolo/trainer.py` | Student, EMA teacher, and training integration |
| `dr_yolo/config.py` | Thresholds, schedules, and supported controls |
| `tests/test_boundaries.py` | Routing, masking, gradient, and empty-target checks |
| `tools/setup_vendor.py` | Pinned upstream dependency setup |
| `tools/predict.py` | Checkpoint-based prediction visualization |

`source_pin.json` preserves provenance of the original local implementation. Its recorded hashes refer to that snapshot, before the portable command-line overrides in this release.

## License and dependencies

Released under GNU AGPL-3.0; see [LICENSE](LICENSE). This implementation uses Ultralytics. Upstream dependencies and datasets retain their respective licenses.
