"""Install the exact upstream checkout used by the DR-YOLO implementation."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'vendor' / 'ultralytics'
COMMIT = 'e544db43838fd058370cad216bf82a7639f29b35'
if VENDOR.exists():
    current = subprocess.check_output(['git', '-C', str(VENDOR), 'rev-parse', 'HEAD'], text=True).strip()
    if current != COMMIT:
        raise SystemExit('Existing vendor checkout differs from the pinned commit; preserve it and use a fresh checkout.')
else:
    VENDOR.parent.mkdir(exist_ok=True)
    VENDOR.mkdir()
    subprocess.run(['git', 'init', str(VENDOR)], check=True)
    subprocess.run(['git', '-C', str(VENDOR), 'remote', 'add', 'origin', 'https://github.com/ultralytics/ultralytics.git'], check=True)
    subprocess.run(['git', '-C', str(VENDOR), 'fetch', '--depth', '1', 'origin', COMMIT], check=True)
    subprocess.run(['git', '-C', str(VENDOR), 'checkout', '--detach', 'FETCH_HEAD'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', str(VENDOR)], check=True)
