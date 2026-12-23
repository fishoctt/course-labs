"""变压器油温实验。用法见说明文档。仅依赖 NumPy。
每行是独立样本。训练时拟合油温变化规律，推断时只输入该行计划。
"""
import argparse
import csv
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np

def unpack(x):
    L, C, D, A, cmd, H = x.astype(np.float64).transpose(2, 0, 1)
    # 只沿同一条记录的时间轴查找最近的非零指令。
    assert np.isin(cmd, [-1, 0, 1]).all() and (cmd[:, 0] != 0).all()
    idx = np.maximum.accumulate(np.where(cmd != 0, np.arange(168), 0), axis=1)
    M = np.take_along_axis(cmd, idx, axis=1)
    return L, C, D, A, M, H

def choose_lags(x, y):
    """先扣除当前计划、前一个训练目标等对温度变化的影响，再比较各个时滞。"""
    L, C, D, A, M, H = unpack(x)
    l, c, d, a, m, h = [v[:, 73:] for v in (L,C,D,A,M,H)]
    result = []
    for mode in (-1, 1):
        i = m == mode
        change = np.diff(y.astype(float), axis=1)[i]
        X = np.column_stack([np.ones_like(change), y[:, :-1][i], l[i]**2,
                             np.tanh(l[i]+0.4*d[i]), a[i], h[i], l[i]])
        X = np.column_stack([X, X*np.tanh(c[i])[:, None]])
        residual = change - X @ np.linalg.lstsq(X, change, rcond=None)[0]
        scores = [np.mean(residual*np.tanh(L[:, 73-k:168-k][i])) for k in range(1,33)]
        result.append(int(np.argmax(np.abs(scores))) + 1)
    return tuple(result)

def delayed(L, M, lags):
    t = np.arange(L.shape[1])
    return np.where(M>0, L[:, np.maximum(t-lags[1],0)], L[:, np.maximum(t-lags[0],0)])

def memory(L, H, rho, deriv=False):
    # 指数加权历史，初始值为零。训练时同时计算对 rho 的导数。
    q = np.stack([np.tanh(L), np.tanh(H)], axis=2).transpose(1,0,2).copy()
    z = np.empty_like(q)
    if deriv:
        dz = np.empty_like(q)
    last = grad = 0.
    for j, current in enumerate(q):
        if deriv:
            grad = dz[j] = rho*grad + last - current
        last = z[j] = rho*last + (1-rho)*current
    return z.T, (dz.T if deriv else None)

def features(x, lags, rho, deriv=False, variant='full'):
    L,C,D,A,M,H = unpack(x)
    if variant == 'raw_command':
        M = x[:,:,4].astype(float)
    if variant == 'only96':
        L,C,D,A,M,H = [v[:,72:] for v in (L,C,D,A,M,H)]
        M = np.empty_like(L)
        state = -1
        for i, cmd in enumerate(x[:,72:,4].T):
            state = M[:,i] = np.where(cmd==0, state, cmd)
    B = delayed(L,M,lags)
    z, dz = memory(L,H,rho,deriv)
    return (L,C,D,A,M,H,B,z[0],z[1]), dz

def thermal(f, p):
    g0,g1,kc,km,kl,kd,kb,rho,b0,b2,bt,ba,bm,bh,bb,bs,br = p
    L,C,D,A,M,H,B,S,R = f
    gate = np.tanh(kc*C + km*M)
    load = np.tanh(kl*L + kd*D)
    delay = np.tanh(kb*B)
    target = b0 + b2*L**2 + bt*load + ba*A + bm*M + bh*H + bb*delay + bs*S + br*R
    return g0+g1*gate, target, (gate,load,delay)

def normal_equations(x,y,lags,p):
    # 训练标签的相邻差分作为目标。等价于最小化 e_t - (1-g_t)*e_(t-1)
    # 的平方和，e 为整条预测轨迹的误差。没有把油温作为测试输入。
    full, dz = features(x,lags,p[7],True)
    f = tuple(v[:,73:] for v in full)
    L,C,D,A,M,H,B,S,R = f
    g,T,(gate,load,delay) = thermal(f,p)
    delta = T - y[:,:-1]
    error = np.diff(y,axis=1) - g*delta
    dg = delta*p[1]*(1-gate**2)
    dl = g*p[10]*(1-load**2)
    J = np.stack([delta,delta*gate,dg*C,dg*M,dl*L,dl*D,g*p[14]*(1-delay**2)*B,
                  g*(p[15]*dz[0,:,73:]+p[16]*dz[1,:,73:]),g,g*L**2,g*load,
                  g*A,g*M,g*H,g*delay,g*S,g*R]).reshape(len(p),-1)
    return J@J.T, J@error.ravel()

def fit(x,y,lags,initial=None):
    # Gauss-Newton 非线性最小二乘。先在子集上初始化，再用全部拟合样本更新。
    p = np.array([.16,.08,.9,-.2,.9,.3,.9,.985,35.,1.8,5.,2.,4.,1.,3.,10.,8.])
    if initial is not None:
        p = initial.copy()
    for n in ([1000]*4+[len(x)]*3 if initial is None else [len(x)]*3):
        mat = np.zeros((len(p),len(p)))
        rhs = np.zeros_like(p)
        for i in range(0,n,500):
            s = slice(i,min(i+500,n))
            G,v = normal_equations(x[s],y[s].astype(float),lags,p)
            mat += G
            rhs += v
        step = np.linalg.solve(mat,rhs)
        p += step
        if n == len(x) and np.max(np.abs(step)) < 1e-6:
            break
    return p

def forecast(x,lags,p,variant='full'):
    # 各批次仅作向量化计算，每个状态都是每个样本单独维护的。
    f,_ = features(x,lags,p[7],variant=variant)
    if variant=='no_memory':
        f = (*f[:-2],0.,0.)
    g,T,_ = thermal(f,p)
    temp = np.full(len(x),37.)
    out = np.empty_like(T)
    for i in range(T.shape[1]):
        temp = out[:,i] = temp + g[:,i]*(T[:,i]-temp)
    return out[:,-96:]

def linear_features(x,carry):
    a = x[:,72:].astype(float)
    if carry:
        a[:,:,4] = unpack(x)[4][:,72:]
    return np.column_stack([np.ones(len(x)*96),a.reshape(-1,6)])

def validate(x,y,n,lags,p):
    truth = y[n:].astype(float)
    vx = x[n:]
    def show(name,pred):
        e = np.abs(pred-truth)
        print(name, 'MAE %.6f'%e.mean(), '24h blocks', np.round(e.reshape(-1,4,24).mean((0,2)),6))
    for carry in [False,True]:
        X = linear_features(x[:n],carry)
        reg = np.linalg.solve(X.T@X,X.T@y[:n].astype(float).ravel())
        show('linear_carry' if carry else 'linear_raw',(linear_features(vx,carry)@reg).reshape(truth.shape))
    for v in ['only96','raw_command','no_memory','full']:
        show(v,forecast(vx,lags,p,v))
    show('always4',forecast(vx,(4,4),p))
    show('always16',forecast(vx,(16,16),p))
    pred = forecast(vx,lags,p)
    assert np.allclose(pred[:1],forecast(vx[:1],lags,p),atol=1e-10,rtol=0)
    e = truth-pred
    g = thermal(features(vx,lags,p[7])[0],p)[0][:,73:]
    noise = e[:,1:]-(1-g)*e[:,:-1]
    print('step residual mean/std/lag1',noise.mean(),noise.std(),
          np.corrcoef(noise[:,1:].ravel(),noise[:,:-1].ravel())[0,1])

def submit(src,out,lags,p):
    tpl = src/'sample_submission.csv'
    if out.resolve() == tpl.resolve():
        raise ValueError('请把输出保存到学生包之外，保留空白模板。')
    with tpl.open(encoding='utf-8-sig',newline='') as file:
        header,*rows = csv.reader(file)
    assert header == ['sample_id']+['y_step_%d'%k for k in range(1,97)]
    assert len(rows)==3389 and all(len(row)==97 and row[0]==str(i) for i,row in enumerate(rows))
    test = np.load(src/'test_x.npy',mmap_mode='r',allow_pickle=False)
    assert test.shape==(3389,168,6)
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('w',encoding='utf-8',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for i in range(0,len(test),256):
            values = forecast(test[i:i+256],lags,p)
            assert np.isfinite(values).all() and values.shape[1]==96
            for j,v in enumerate(values):
                writer.writerow([rows[i+j][0]] + [format(z,'.8f') for z in v])
    with out.open(encoding='utf-8',newline='') as file:
        check = csv.reader(file)
        assert next(check)==header
        count=0
        for i,row in enumerate(check):
            assert row[0]==str(i) and len(row)==97 and np.isfinite(np.asarray(row[1:],float)).all()
            count+=96
        assert count==325344
    print('verified',count,out)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path,help='学生包目录')
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'sample_submission.csv')
    args=parser.parse_args()
    x,y=[np.load(args.data/(name+'.npy'),allow_pickle=False) for name in ('train_x','train_y')]
    assert x.shape==(13673,168,6) and y.shape==(13673,96)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    print('no new command',np.sum(np.all(x[:,72:,4]==0,axis=1)))
    n = 12000
    lags=choose_lags(x[:2500],y[:2500])
    print('lags',lags)
    p=fit(x[:n],y[:n],lags)
    print('training fit',p)
    validate(x,y,n,lags,p)
    p=fit(x,y,lags,p)
    print('final fit',p)
    submit(args.data,args.out,lags,p)

if __name__=='__main__':
    main()
