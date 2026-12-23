from pathlib import Path
import csv, json, sys
from statistics import mean
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent/'cnn'/'results'
records = Path(__file__).resolve().parents[1]/'records'/'cnn_metrics.json'
saved = json.loads(records.read_text(encoding='utf-8'))

def macro_f1(rows):
    m=[[0]*10 for i in range(10)]
    for r in rows:
        m[int(r['true_label'])][int(r['predicted_label'])]+=1
    per_class=[]
    for i in range(10):
        n=sum(m[i])+sum(row[i] for row in m)
        per_class.append(2*m[i][i]/n if n else 0)
    return mean(per_class)

for version in ['V0','V1','V2']:
    file = root/(version+'_oof_predictions.csv')
    if not file.exists():
        file = root/(version+'_oof.csv')
    with file.open(encoding='utf-8-sig') as fp:
        rows=list(csv.DictReader(fp))
    assert len(rows)==378
    folds=[[r for r in rows if int(r['fold'])==i] for i in range(1,5)]
    assert [len(f) for f in folds]==[95,95,94,94]
    scores=[macro_f1(f) for f in folds]
    matches = (all(abs(a-b)<1e-10 for a,b in zip(scores,saved[version]['fold_f1']))
               and abs(macro_f1(rows)-saved[version]['oof_f1'])<1e-10)
    print("与存档一致" if matches else "与存档有差异，请核对环境和随机种子")
    print(version, 'fold mean',mean(scores),'pooled',macro_f1(rows))
