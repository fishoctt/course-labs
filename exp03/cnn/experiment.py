import os, sys, csv, json, time, hashlib, random, platform
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ['EXPERIMENT_DATA'])
RUN = ROOT / 'results'
RUN.mkdir(exist_ok=True)
SEED = 20261123
EPOCHS = 100
VERSIONS = ['V0', 'V1', 'V2']

def readcsv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def writecsv(path, rows):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def load_data():
    rows = readcsv(DATA/'train.csv'); test = readcsv(DATA/'sample_submission.csv')
    y = np.array([int(r['label']) for r in rows])
    arrays, hashes, modes, shapes = {}, {}, {}, {}
    for part, items in [('train',rows),('test',test)]:
        arr=[]; hashes[part]=[]; modes[part]={}; shapes[part]={}
        ids=[r['image_id'] for r in items]
        assert len(ids)==len(set(ids))==378
        assert set(ids)=={p.stem for p in (DATA/part).glob('*.png')}
        for r in items:
            with Image.open(DATA/part/(r['image_id']+'.png')) as im:
                im.load(); modes[part][im.mode]=modes[part].get(im.mode,0)+1
                shapes[part][str(im.size)]=shapes[part].get(str(im.size),0)+1
                a=np.array(im.convert('RGB')); arr.append(a)
                hashes[part].append(hashlib.sha256(a.tobytes()).hexdigest())
        arrays[part]=np.stack(arr)
    audit={'train_n':len(rows),'test_n':len(test),'classes':readcsv(DATA/'classes.csv'),
           'class_counts':np.bincount(y,minlength=10).tolist(),'modes':modes,'sizes':shapes,
           'duplicate_pixels_train':len(rows)-len(set(hashes['train'])),
           'duplicate_pixels_test':len(test)-len(set(hashes['test'])),
           'pixel_overlap_train_test':len(set(hashes['train'])&set(hashes['test'])),
           'id_overlap_train_test':len(set(r['image_id'] for r in rows)&set(r['image_id'] for r in test)),
           'sample_template_labels':sorted(set(r['label'] for r in test)),
           'csv_sha256':{p:hashlib.sha256((DATA/p).read_bytes()).hexdigest() for p in ['train.csv','classes.csv','sample_submission.csv']}}
    assert set(y)==set(range(10))
    (RUN/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    return arrays['train'],y,arrays['test'],rows,test

def main():
    import torch
    from torch import nn
    import torch.nn.functional as F
    import sklearn
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import f1_score,accuracy_score,confusion_matrix,precision_recall_fscore_support
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    X,y,T,rows,test=load_data()
    X=torch.tensor(X.transpose(0,3,1,2).copy(),dtype=torch.float32)/255
    T=torch.tensor(T.transpose(0,3,1,2).copy(),dtype=torch.float32)/255
    Y=torch.tensor(y,dtype=torch.long)
    splits=list(StratifiedKFold(4,shuffle=True,random_state=SEED).split(np.zeros(len(y)),y))
    fold_ids=np.zeros(len(y),dtype=int)
    for k,(_,va) in enumerate(splits): fold_ids[va]=k+1
    writecsv(RUN/'fold_assignments.csv',[dict(image_id=r['image_id'],label=int(y[i]),fold=int(fold_ids[i])) for i,r in enumerate(rows)])

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            blocks=[]
            for a,b in [(3,16),(16,32),(32,64)]:
                blocks.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)])
            self.features=nn.Sequential(*blocks)
            self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(64*4*4,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,10))
        def forward(self,x): return self.classifier(self.features(x))

    def seed_all(s): random.seed(s);np.random.seed(s);torch.manual_seed(s)
    def norm(x,mu,sd): return (x-mu)/sd
    def augment(x,g):
        pad=F.pad(x,(4,4,4,4),mode='reflect')
        offsets=torch.randint(0,9,(len(x),2),generator=g)
        out=torch.stack([pad[i,:,int(o[0]):int(o[0])+32,int(o[1]):int(o[1])+32] for i,o in enumerate(offsets)])
        flip=torch.rand(len(x),generator=g)<.5
        out[flip]=out[flip].flip(-1)
        return out

    def train(version,tr,va,fold):
        seed=SEED+fold
        seed_all(seed)
        model=SmallCNN()
        mu=X[tr].mean((0,2,3),keepdim=True);sd=X[tr].std((0,2,3),keepdim=True).clamp_min(.0001)
        counts=np.bincount(y[tr],minlength=10)
        weights=torch.tensor(len(tr)/(10*counts),dtype=torch.float32) if version=='V2' else None
        criterion=nn.CrossEntropyLoss(weight=weights)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS,eta_min=.00003)
        shuffle_g=torch.Generator().manual_seed(seed+1000)
        aug_g=torch.Generator().manual_seed(seed+2000)
        curves=[];start=time.time()
        for ep in range(1,EPOCHS+1):
            model.train();loss_sum=0
            order=torch.tensor(tr)[torch.randperm(len(tr),generator=shuffle_g)]
            for idx in order.split(32):
                batch=X[idx]
                if version!='V0': batch=augment(batch,aug_g)
                optimizer.zero_grad(set_to_none=True)
                loss=criterion(model(norm(batch,mu,sd)),Y[idx]);loss.backward();optimizer.step()
                loss_sum+=float(loss.detach())*len(idx)
            sched.step()
            if ep==1 or ep%5==0 or ep==EPOCHS:
                model.eval()
                with torch.no_grad():
                    train_logits=model(norm(X[tr],mu,sd));train_pred=train_logits.argmax(1).numpy()
                    rec={'epoch':ep,'optimization_loss':loss_sum/len(tr),'train_accuracy':float(accuracy_score(y[tr],train_pred)),'train_macro_f1':float(f1_score(y[tr],train_pred,labels=range(10),average='macro',zero_division=0)),'train_ce':float(F.cross_entropy(train_logits,Y[tr]))}
                    if va is not None:
                        logits=model(norm(X[va],mu,sd));pred=logits.argmax(1).numpy()
                        rec.update(val_ce=float(F.cross_entropy(logits,Y[va])),val_macro_f1=float(f1_score(y[va],pred,labels=range(10),average='macro',zero_division=0)),val_accuracy=float(accuracy_score(y[va],pred)))
                curves.append(rec)
            if ep%25==0: print(f'{version} fold={fold} epoch={ep} elapsed={time.time()-start:.1f}s',flush=True)
        model.eval()
        torch.save({'state_dict':model.state_dict(),'mean':mu,'std':sd,'version':version,'epochs':EPOCHS,'seed':seed},RUN/f'{version}_fold{fold}.pt')
        probs=None
        if va is not None:
            with torch.no_grad(): probs=model(norm(X[va],mu,sd)).softmax(1).numpy()
        return probs,curves,model,mu,sd,time.time()-start

    summary={}; allcurves={}; metrics=[]
    for v in VERSIONS:
        oof=np.zeros((len(y),10),dtype=np.float32); allcurves[v]=[];fold_scores=[]
        for k,(tr,va) in enumerate(splits,1):
            probs,curves,model,mu,sd,elapsed=train(v,tr,va,k)
            oof[va]=probs; allcurves[v].append(curves)
            score=float(f1_score(y[va],probs.argmax(1),labels=range(10),average='macro',zero_division=0));fold_scores.append(score)
            metrics.append({'version':v,'fold':k,'train_n':len(tr),'val_n':len(va),'macro_f1':score,'accuracy':float(accuracy_score(y[va],probs.argmax(1))),'seconds':elapsed,'mean':mu.flatten().tolist(),'std':sd.flatten().tolist(),'train_counts':np.bincount(y[tr],minlength=10).tolist(),'val_counts':np.bincount(y[va],minlength=10).tolist()})
            print(f'FINISHED {v} fold {k} F1={score:.6f}',flush=True)
            (RUN/'fold_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
            (RUN/'curves.json').write_text(json.dumps(allcurves,indent=2),encoding='utf-8')
        pred=oof.argmax(1);p,r,f,s=precision_recall_fscore_support(y,pred,labels=range(10),zero_division=0)
        summary[v]={'fold_f1':fold_scores,'mean_f1':float(np.mean(fold_scores)),'std_f1':float(np.std(fold_scores,ddof=1)),
                    'oof_f1':float(f1_score(y,pred,labels=range(10),average='macro',zero_division=0)),'oof_accuracy':float(accuracy_score(y,pred)),
                    'per_class':{'precision':p.tolist(),'recall':r.tolist(),'f1':f.tolist(),'support':s.tolist()},'confusion_matrix':confusion_matrix(y,pred,labels=range(10)).tolist()}
        np.save(RUN/f'{v}_oof.npy',oof)
        writecsv(RUN/f'{v}_oof_predictions.csv',[dict(image_id=rows[i]['image_id'],true_label=int(y[i]),predicted_label=int(pred[i]),confidence=float(oof[i,pred[i]]),fold=int(fold_ids[i])) for i in range(len(y))])
        (RUN/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    best=max(VERSIONS,key=lambda v:summary[v]['mean_f1'])
    _,curves,model,mu,sd,elapsed=train(best,np.arange(len(y)),None,0)
    with torch.no_grad(): probs=model(norm(T,mu,sd)).softmax(1).numpy()
    pred=probs.argmax(1)
    writecsv(RUN/'submission.csv',[dict(image_id=row['image_id'],label=int(pred[i])) for i,row in enumerate(test)])
    assert [r['image_id'] for r in readcsv(RUN/'submission.csv')]==[r['image_id'] for r in test]
    result={'selected_version':best,'epochs':EPOCHS,'seed':SEED,'batch_size':32,'lr':.003,'min_lr':.00003,'weight_decay':.001,'dropout':.3,'folds':4,'parameter_count':sum(p.numel() for p in model.parameters()),'test_prediction_counts':np.bincount(pred,minlength=10).tolist(),'full_train_seconds':elapsed,'full_train_final':curves[-1],'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'platform':platform.platform(),'processor':platform.processor(),'threads':4,'device':'CPU','full_train_mean':mu.flatten().tolist(),'full_train_std':sd.flatten().tolist()}
    (RUN/'final.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (RUN/'full_train_curves.json').write_text(json.dumps(curves,indent=2),encoding='utf-8')
    print(json.dumps({'summary':summary,'final':result}),flush=True)

if __name__=='__main__':
    if '--audit' in sys.argv:
        load_data(); print((RUN/'audit.json').read_text(encoding='utf-8'))
    else: main()
