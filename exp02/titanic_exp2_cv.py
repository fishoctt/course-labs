# 1. Data audit and cleanup
from pathlib import Path
from time import perf_counter
import sys, platform, numpy as np, pandas as pd, PIL
from PIL import Image, ImageDraw, ImageFont
import sklearn
from sklearn.model_selection import StratifiedKFold
print("scikit-learn", sklearn.__version__)

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
print(platform.python_version(), np.__version__, pd.__version__, PIL.__version__)
a = pd.read_csv(root / "titanic_student_train_polluted.csv")
y = a.pop("Survived").to_numpy()
assert len(a) == 445 and np.isin(y, [0, 1]).all()
flags = "Age Fare SibSp Parch Pclass Embarked".split()

def clean(raw):
    t = raw.copy()
    def norm(c):
        return t[c].str.strip().str.lower()
    t["Pclass"] = norm("Pclass").map({
        "1": 1, "2": 2, "3": 3, "first": 1, "second": 2, "third": 3})
    t["Sex"] = norm("Sex").map(dict(m="male", man="male", male="male",
                                    f="female", woman="female", female="female"))
    assert t.Sex.notna().all()
    t["Embarked"] = norm("Embarked").map(dict(
        s="S", c="C", q="Q", southampton="S", cherbourg="C", queenstown="Q"))
    for c, cap in zip(["Age", "SibSp", "Parch", "Fare"], [120, 8, 6, 1000]):
        v = pd.to_numeric(t[c], errors="coerce")
        ok = v.between(0, cap)
        if c == "Fare":
            ok &= v < cap
        if c in ("SibSp", "Parch"):
            ok &= (v % 1 == 0)
        t[c] = v.where(ok)
    s = norm("Cabin").str.upper()
    t["Cabin"] = s.where(s.str.fullmatch(r"[A-GT]\d*( [A-GT]\d*)*"))
    print(pd.DataFrame(dict(raw_na=raw.isna().sum(), na=t.isna().sum(),
                            raw_unique=raw.nunique(), valid_unique=t.nunique())))
    return t, t[flags].isna().to_numpy(float)

def prepare(fit_rows, other):
    tr, mt = clean(fit_rows)
    te, me = clean(other)

    # 2. Fit on training rows only
    for c in ["Pclass", "Embarked", "SibSp", "Parch"]:
        v = tr[c].mode()[0] if c in ["Pclass", "Embarked"] else tr[c].median()
        for t in [tr, te]:
            t[c] = t[c].fillna(v)
    for c, keys in [("Age", ["Sex", "Pclass"]), ("Fare", ["Pclass"])]:
        g = tr.groupby(keys)[c].median().rename("fill")
        back = tr[c].median()
        print(c, g, back)
        for t in [tr, te]:
            t[c] = t[c].fillna(t.join(g, on=keys)["fill"]).fillna(back)

    freq = tr.Cabin.str[0].value_counts()
    keep = sorted(freq[freq >= 10].index)
    print(freq)
    levels = {"Pclass": [1, 2, 3], "Sex": ["female", "male"],
              "Embarked": ["C", "Q", "S"], "Deck": keep + ["Other", "Missing"]}

    def numeric(t):
        return np.column_stack([t.Age, np.log1p(t.Fare), t.SibSp, t.Parch])

    mu, sd = numeric(tr).mean(0), numeric(tr).std(0)
    print(mu, sd)

    def matrix(t, missing):
        deck = t.Cabin.str[0]
        t["Deck"] = deck.where(deck.isin(keep), "Other")
        t["Deck"] = t.Deck.mask(deck.isna(), "Missing")
        print(t.isna().sum(), t.nunique(), t.Deck.value_counts())
        alone = (t.SibSp + t.Parch == 0).to_numpy()
        cols = []
        for c, values in levels.items():
            assert t[c].isin(values).all()
            cols.extend((t[c] == v).to_numpy() for v in values)
        x = np.column_stack([(numeric(t) - mu) / sd, missing, alone, *cols])
        assert x.shape == (len(t), 21 + len(keep)) and np.isfinite(x).all()
        return x

    return matrix(tr, mt), matrix(te, me), keep

def knn(X, y, T, k):
    d = T[:, None, :] - X[None, :, :]
    dist = np.einsum("qnd,qnd->qn", d, d)
    idx = np.argsort(dist, axis=1, kind="stable")[:, :k]
    return (y[idx].sum(1) > k / 2).astype(int)

ks = [3, 5, 7, 11]
# 3. Five-fold validation on training data alone
split = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = []
seen = np.zeros(len(y), dtype=int)
for fold, (i, j) in enumerate(split.split(a, y), start=1):
    assert len(i) == 356 and len(j) == 89 and not np.intersect1d(i, j).size
    seen[j] += 1
    A, B, keep = prepare(a.iloc[i], a.iloc[j])
    hits = [(knn(A, y[i], B, k) == y[j]).sum() for k in ks]
    scores.append(np.array(hits) / len(j))
    print("fold", fold, np.bincount(y[j]), keep, A.shape, np.array(hits))
assert (seen == 1).all()
scores = np.array(scores)
avg, spread = scores.mean(0), scores.std(0, ddof=1)
best = ks[avg.argmax()]
print("folds (%)", np.round(scores * 100, 2))
print("means, sample SD, selected k", avg * 100, spread * 100, best)

# 4. Refit on all 445 records and time full-test predictions
b = pd.read_csv(root / "titanic_student_test_polluted.csv")
assert len(b) == 446 and list(a) == list(b)
X, T, keep = prepare(a, b)
assert X.shape == (445, 25) and T.shape == (446, 25)
pred = {k: knn(X, y, T, k) for k in ks}
times = {k: [] for k in ks}
rng = np.random.default_rng(42)
for _ in range(31):
    for k in rng.permutation(ks).tolist():
        start = perf_counter()
        out = knn(X, y, T, k)
        times[k].append(perf_counter() - start)
        assert np.array_equal(out, pred[k])
for k in ks:
    print(k, "median seconds", np.median(times[k]))

# 5. Network forward pass, loss and gradient descent
def train(rate):
    init = np.random.default_rng(42)
    shuffle = np.random.default_rng(42)
    W = init.normal(0, np.sqrt(2/25), (25, 16))
    V = init.normal(0, np.sqrt(1/16), (16, 1))
    b, c = np.zeros((1, 16)), np.zeros((1, 1))

    def forward(x):
        h = np.maximum(x @ W + b, 0)
        z = h @ V + c
        p = 1 / (1 + np.exp(-z))
        return h, z, p

    def loss():
        z = forward(X)[1].ravel()
        return np.mean(np.logaddexp(0, z) - y * z)

    history = [loss()]
    for epoch in range(500):
        order = shuffle.permutation(len(X))
        for i in range(0, len(X), 32):
            j = order[i:i+32]
            h, z, p = forward(X[j])
            dz = (p - y[j, None]) / len(j)
            dh = (dz @ V.T) * (h > 0)
            dV, dc = h.T @ dz, dz.sum(0)
            dW, db = X[j].T @ dh, dh.sum(0)
            W -= rate * dW
            b -= rate * db
            V -= rate * dV
            c -= rate * dc
        history.append(loss())
    acc = ((forward(X)[2].ravel() >= .5) == y).mean()
    print(rate, acc, np.array(history)[[0, 1, 50, 500]],
          "increases", (np.diff(history) > 0).sum())
    return (forward(T)[2].ravel() >= .5).astype(int), history

# 6. Score after prediction
curves = {}
for lr in [.1, .01, .001, .0001]:
    pred[lr], curves[lr] = train(lr)
out = Path("results/exp02")
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({("knn_" if key in ks else "nn_") + str(key): values
              for key, values in pred.items()}).to_csv(out / "predictions.csv", index=False)
truth_file = root / "titanic_teacher_test_ground_truth.csv"
if truth_file.is_file():
    truth = pd.read_csv(truth_file)
    assert list(truth) == ["Survived"] and len(truth) == len(T)
    r = truth.Survived.to_numpy()
    assert np.isin(r, [0, 1]).all()
    for k, p in pred.items():
        cm = np.bincount(2*r + p, minlength=4).reshape(2, 2)
        print(k, (p == r).sum(), (p == r).mean(), cm)
    for k in sorted({7, best}):
        paired = 2*(pred[k] == r) + (pred[.01] == r)
        print("paired", k, np.bincount(paired, minlength=4))
else:
    print("未提供教师标签，跳过测试评分，已保存八组预测。")

# 7. Plot every epoch using Pillow
im = Image.new("RGB", (1800, 820), "white")
draw = ImageDraw.Draw(im)
font = ImageFont.load_default(size=36)
def label(x, y0, s):
    draw.text((x, y0), s, font=font, fill="#20364C", anchor="mm")

def point(i, v):
    return (130 + i * 3.2, 721 - (v - .2) * 900)

for j in range(2, 9):
    y0 = point(0, j / 10)[1]
    draw.line((130, y0, 1730, y0), "#D6DFE6", 2)
    label(67, y0, f"{j/10:.1f}")
for i in range(0, 501, 100):
    label(point(i, 0)[0], 762, str(i))
label(225, 63, "Training loss")
label(931, 786, "Epoch")
colors = ["#B34925", "#006C73", "#3159A0", "#835395"]
for j, (lr, data) in enumerate(curves.items()):
    x = 530 + 305*j
    draw.line((x, 63, x+72, 63), colors[j], 8)
    label(x + 161, 63, str(lr))
    draw.line([point(i, v) for i, v in enumerate(data)], colors[j], 5)
im.save(out / "loss.png")
