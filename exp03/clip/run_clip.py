import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent
(WORK.parent/'outputs').mkdir(exist_ok=True)

import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer

from prepare import ROOT, read_csv

MODEL = Path(os.environ.get('CLIP_MODEL_DIR', WORK/'clip_model'))
ART = WORK/'clip_results'
ART.mkdir(exist_ok=True)
CFG = json.loads((MODEL/'preprocessor_config.json').read_text())
MEAN = np.array(CFG['image_mean'], dtype=np.float32)
STD = np.array(CFG['image_std'], dtype=np.float32)

def unit(x):
    assert np.isfinite(x).all() and (np.linalg.norm(x, axis=1) > 0).all()
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def load_session(kind):
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 8
    return ort.InferenceSession(str(MODEL/f'{kind}_model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])

def text_vectors(names):
    prompts = [f"a photo of {'an' if name[0] in 'aeiou' else 'a'} {name}." for name in names]
    tokenizer = Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    tokenizer.enable_padding(pad_id=49407, pad_token='<|endoftext|>')
    encoded = tokenizer.encode_batch(prompts)
    sess = load_session('text')
    values = {'input_ids':[x.ids for x in encoded], 'attention_mask':[x.attention_mask for x in encoded]}
    feed = {i.name:np.array(values[i.name],dtype=np.int64 if 'int64' in i.type else np.int32) for i in sess.get_inputs()}
    embedding, = sess.run(['text_embeds'],feed)
    assert embedding.shape == (10,512)
    return unit(embedding), prompts

def preprocess(path):
    with Image.open(path) as im:
        assert im.size == (32,32)
        im = im.convert('RGB').resize((CFG['crop_size']['width'], CFG['crop_size']['height']),Image.Resampling(CFG['resample']))
        rgb = np.asarray(im, dtype=np.float32) * np.float32(CFG['rescale_factor'])
    return ((rgb-MEAN)/STD).transpose(2,0,1)

def embed_images(sess, split, rows, revision):
    ids = [r['image_id'] for r in rows]
    key = hashlib.sha256(('v1/'+revision+'/'+split+'/'+'/'.join(ids)).encode()).hexdigest()[:16]
    cache = ART/f'{split}_{key}.npy'
    if cache.exists():
        embeds = np.load(cache, allow_pickle=False)
        assert embeds.shape == (len(ids),512)
        return unit(embeds)
    data = []
    start = time.monotonic()
    for i in range(0,len(rows),8):
        batch = ids[i:i+8]
        values = np.ascontiguousarray([preprocess(ROOT/split/(k+'.png')) for k in batch])
        out, = sess.run(['image_embeds'],{sess.get_inputs()[0].name:values})
        assert out.shape == (len(batch),512)
        data.append(out)
        if i%96 == 0 or i+len(batch)==len(rows):
            print(split,i+len(batch),'/',len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
    embeds = unit(np.concatenate(data))
    np.save(cache,embeds)
    return embeds

def evaluate(y,pred):
    return {'n':len(y),'correct':int(np.sum(y==pred)),'accuracy':float(accuracy_score(y,pred)),
            'macro_f1':float(f1_score(y,pred,average='macro',labels=np.arange(10),zero_division=0)),
            'f1_by_class':f1_score(y,pred,average=None,labels=np.arange(10),zero_division=0).tolist(),
            'confusion':confusion_matrix(y,pred,labels=np.arange(10)).tolist()}

def main():
    train, test = read_csv('train.csv'), read_csv('sample_submission.csv')
    classes = sorted(read_csv('classes.csv'),key=lambda r:int(r['label']))
    assert [r['label'] for r in classes] == list(map(str, range(10)))
    names = ['car' if r['class']=='automobile' else r['class'] for r in classes]
    source = json.loads((WORK/'source.json').read_text())
    text_emb, prompts = text_vectors(names)
    vision = load_session('vision')
    train_emb = embed_images(vision, 'train', train, source['revision'])
    scores = train_emb@text_emb.T
    pred_train = scores.argmax(axis=1)
    y = np.array([int(r['label']) for r in train])
    support, val = train_test_split(np.arange(len(train)),test_size=.5,stratify=y,random_state=2718)
    summary = {'source':source['repo'],'revision':source['revision'],'prompts':prompts,
               'holdout':evaluate(y[val],pred_train[val]), 'all_labeled':evaluate(y,pred_train)}
    print('HOLDOUT',summary['holdout']['macro_f1'],summary['holdout']['correct'],'/',len(val),
          'ALL LABELED',summary['all_labeled']['macro_f1'],flush=True)
    (ART/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    with (ART/'validation.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['image_id','truth','prediction'])
        w.writerows((train[i]['image_id'],y[i],pred_train[i]) for i in sorted(val))
    test_emb = embed_images(vision, 'test', test, source['revision'])
    test_scores = test_emb@text_emb.T
    pred = test_scores.argmax(axis=1)
    np.savez_compressed(ART/'scores.npz',train=scores,test=test_scores)
    output = WORK.parent/'outputs'/'submission_clip.csv'
    pending = ART/'submission_clip.pending.csv'
    with pending.open('w',encoding='utf-8',newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id','label'])
        w.writerows((r['image_id'],int(p)) for r,p in zip(test,pred,strict=True))
    with pending.open(encoding='utf-8',newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(test[0])
        check = list(reader)
    assert len(test) == len(check) == len({r['image_id'] for r in check}) == 378
    assert [r['image_id'] for r in check] == [r['image_id'] for r in test]
    assert [int(r['label']) for r in check] == pred.tolist() and set(pred)<=set(range(10))
    os.replace(pending,output)
    print('VERIFIED',output.name,'rows',len(check),'labels',np.bincount(pred,minlength=10).tolist(),flush=True)

if __name__ == '__main__':
    main()
