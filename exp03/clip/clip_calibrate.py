import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from run_clip import ART, WORK, evaluate, read_csv, unit

def text_bias(scores, y):
    logits = 100*scores.astype('float64')
    target_counts = np.bincount(y,minlength=10)
    def objective(b):
        adjusted = logits+b
        loss = (logsumexp(adjusted,axis=1)-adjusted[np.arange(len(y)),y]).sum() + .5*(b@b)
        grad = softmax(adjusted,axis=1).sum(0)-target_counts+b
        return loss,grad
    solution = minimize(objective,np.zeros(10),jac=True,method='L-BFGS-B')
    assert solution.success, solution.message
    return solution.x

def predictions(method,fit_x,fit_s,y,target_x,target_s,c):
    if method=='text_bias':
        return (100*target_s+text_bias(fit_s,y)).argmax(axis=1)
    if method=='prototype':
        centers=unit(np.stack([fit_x[y==i].mean(axis=0) for i in range(10)]))
        return (target_x@centers.T).argmax(axis=1)
    # Center and scale all features by the same scalar. This preserves cosine geometry.
    center=fit_x.mean(axis=0)
    radius=np.linalg.norm(fit_x-center,axis=1).mean()
    linear=LogisticRegression(C=c,class_weight='balanced',solver='lbfgs',max_iter=1000)
    linear.fit((fit_x-center)/radius,y)
    return linear.predict((target_x-center)/radius)

def main():
    train, test = read_csv('train.csv'),read_csv('sample_submission.csv')
    summary=json.loads((ART/'metrics.json').read_text())
    def load(split, table):
        ids='/'.join(row['image_id'] for row in table)
        key=hashlib.sha256(('v1/'+summary['revision']+'/'+split+'/'+ids).encode()).hexdigest()[:16]
        return np.load(ART/f'{split}_{key}.npy')
    x=load('train',train)
    t=load('test',test)
    saved=np.load(ART/'scores.npz')
    s,ts=saved['train'],saved['test']
    y=np.array([int(r['label']) for r in train])
    fit,val=train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=2718)
    with (ART/'validation.csv').open(encoding='utf8') as f:
        assert {r['image_id'] for r in csv.DictReader(f)}=={train[i]['image_id'] for i in val}
    assert np.isclose(evaluate(y[val],s[val].argmax(axis=1))['macro_f1'],summary['holdout']['macro_f1'])
    cv=StratifiedKFold(n_splits=4,shuffle=True,random_state=2718)
    validation={}
    held_preds={}
    settings={}
    for method in ['text_bias','prototype','linear']:
        scores_inner={}
        for c in ([.1,1,10,100] if method=='linear' else [1]):
            oof=np.full(len(fit),-1)
            for a,b in cv.split(x[fit],y[fit]):
                oof[b]=predictions(method,x[fit[a]],s[fit[a]],y[fit[a]],x[fit[b]],s[fit[b]],c)
            scores_inner[c]=f1_score(y[fit],oof,average='macro',labels=np.arange(10))
        best=max(scores_inner,key=scores_inner.get)
        settings[method]=best
        held_preds[method]=predictions(method,x[fit],s[fit],y[fit],x[val],s[val],best)
        validation[method]={'inner_oof':scores_inner,'c':best,'holdout':evaluate(y[val],held_preds[method])}
        print(method,'training CV',round(scores_inner[best],4),'holdout',round(validation[method]['holdout']['macro_f1'],5),
              'correct',validation[method]['holdout']['correct'],flush=True)
    (ART/'calibration_metrics.json').write_text(json.dumps(validation,indent=2))
    with (ART/'calibration_holdout.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f); w.writerow(['image_id','truth','zero_shot',*held_preds])
        for j,i in enumerate(val):
            w.writerow([train[i]['image_id'],y[i],s[i].argmax(),*[p[j] for p in held_preds.values()]])
    if len(sys.argv)>1:
        method=sys.argv[1]
        assert method in held_preds
        final=predictions(method,x,s,y,t,ts,settings[method])
        pending=ART/'calibrated.pending.csv'
        with pending.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['image_id','label'])
            w.writerows((r['image_id'],int(p)) for r,p in zip(test,final,strict=True))
        with pending.open(newline='',encoding='utf-8') as f:
            reader=csv.DictReader(f); rows=list(reader)
            assert reader.fieldnames==list(test[0]) and len(rows)==len(test)==378
            assert [r['image_id'] for r in rows]==[r['image_id'] for r in test]
            assert len({r['image_id'] for r in rows})==378
            assert [int(r['label']) for r in rows]==final.tolist() and set(final)<=set(range(10))
        output=WORK.parent/'outputs'/f'submission_clip_{method}.csv'
        os.replace(pending,output)
        print('Test submission',output.name,'counts',np.bincount(final,minlength=10).tolist(),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
