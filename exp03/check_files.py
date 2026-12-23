"""按模板行序比较分类文件。仅核对预测差异，不将预测当作真实标签。"""
import argparse, csv
from pathlib import Path
from collections import Counter

parser=argparse.ArgumentParser()
parser.add_argument('template', type=Path)
parser.add_argument('submitted', type=Path)
parser.add_argument('candidates',nargs='+',type=Path)
args=parser.parse_args()

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

ids=[r['image_id'] for r in read(args.template)]
assert len(ids)==len(set(ids))==378
def check(path):
    rows=read(path)
    assert [r['image_id'] for r in rows]==ids
    pred=[int(r['label']) for r in rows]
    assert set(pred)<=set(range(10))
    counts=Counter(pred)
    print(path.name, [counts[k] for k in range(10)])
    return pred
s=check(args.submitted)
for path in args.candidates:
    p=check(path)
    print('different labels:',sum(a!=b for a,b in zip(p,s)))
