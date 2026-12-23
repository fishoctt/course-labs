import csv, os
from pathlib import Path
ROOT = Path(os.environ['EXPERIMENT_DATA'])
WORK = Path(__file__).resolve().parent
def read_csv(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
