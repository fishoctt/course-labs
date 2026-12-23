import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path
import numpy as np
import time

import argparse
parser = argparse.ArgumentParser(description="实验一：三种逻辑回归与补充验证")
parser.add_argument("data", type=Path, help="第一次实验输入目录")
parser.add_argument("--truth", type=Path, help="第二次实验的教师标签路径")
parser.add_argument("--tuned", type=Path, help="原提交文件，仅供事后对比")
parser.add_argument("--out", type=Path, default=Path("results/exp01"))
parser.add_argument("--plot", action="store_true")
args = parser.parse_args()
if args.out.resolve() == args.data.resolve():
    parser.error("请用独立目录保存输出。")
args.out.mkdir(parents=True, exist_ok=True)
INPUT = args.data / "titanic_student_train_polluted.csv"
OUTPUT = args.out / "titanic_cleaned.csv"

def to_decimal(value):
    try:
        number = Decimal(value)
        return number if number.is_finite() else None
    except InvalidOperation:
        return None


with INPUT.open("r", encoding="utf-8-sig", newline="") as source:
    reader = csv.DictReader(source)
    columns = reader.fieldnames
    rows = list(reader)

cleaned_rows = []

for row in rows:
    # 规则 1：去除所有字段首尾的多余空格。
    row = {column: value.strip() for column, value in row.items()}

    # 规则 2：统一舱位等级写法；无效值（如 0）置空。
    pclass_map = {
        "1": "1", "first": "1",
        "2": "2", "second": "2",
        "3": "3", "third": "3",
    }
    row["Pclass"] = pclass_map.get(row["Pclass"].lower(), "")

    # 规则 3：统一性别写法。
    sex_map = {
        "male": "male", "man": "male",
        "female": "female", "woman": "female", "f": "female",
    }
    row["Sex"] = sex_map.get(row["Sex"].lower(), "")

    # 规则 4：统一登船港口写法；未知代码 X 置空。
    embarked_map = {
        "s": "S", "southampton": "S",
        "c": "C", "cherbourg": "C",
        "q": "Q", "queenstown": "Q",
    }
    row["Embarked"] = embarked_map.get(row["Embarked"].lower(), "")

    # 规则 5：年龄只接受 0～120；-5、150、999 等置空。
    # 原本缺失的年龄继续留空。
    age = to_decimal(row["Age"])
    if age is None or not 0 <= age <= 120:
        row["Age"] = ""

    # 规则 6：票价须非负且小于 1000；-1、9999 置空。
    # 保留 0 和 512.3292，不单凭数值较高就删除。
    fare = to_decimal(row["Fare"])
    if fare is None or not 0 <= fare < 1000:
        row["Fare"] = ""

    # 规则 7：SibSp、Parch 须为非负整数，上限分别为 8、6。
    # 20、99 等超出范围的值置空。
    for column, upper in (("SibSp", 8), ("Parch", 6)):
        number = to_decimal(row[column])
        if number is None or number != number.to_integral_value() or not 0 <= number <= upper:
            row[column] = ""
        else:
            row[column] = str(int(number))

    # 规则 8：Cabin 缺失值保留为空，不猜测舱位。
    # 规则 9：没有乘客 ID，不自动删除整行相同的记录。
    cleaned_rows.append(row)
with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    wt = csv.DictWriter(f, fieldnames=columns)
    wt.writeheader()
    wt.writerows(cleaned_rows)

NUMERIC_COLUMNS = ("Age", "Fare", "SibSp", "Parch")
CATEGORICAL_COLUMNS = ("Pclass", "Sex", "Embarked")


def numeric_array(data_rows):
    """空字符串转为 NaN，其余数值转为 float。"""
    return np.array([
        [float(row[column]) if row[column] else np.nan
         for column in NUMERIC_COLUMNS]
        for row in data_rows
    ], dtype=float)


def fit_preprocessor(training_rows):
    """只用训练数据计算填补值、标准化参数和类别。"""
    numeric = numeric_array(training_rows)

    # 规则 1：Age、Fare、SibSp、Parch 分别用训练集的中位数填补。
    medians = np.nanmedian(numeric, axis=0)
    numeric = np.where(np.isnan(numeric), medians, numeric)

    # 规则 2：Fare 先做 log1p，压缩数值减小较高票价的影响。
    numeric[:, 1] = np.log1p(numeric[:, 1])

    # 规则 3：标准化参数。
    means = numeric.mean(axis=0)
    stds = numeric.std(axis=0)
    stds[stds == 0] = 1.0

    # 规则 4：类别空值记为 Unknown；类别列表只从训练集确定。
    categories = {
        column: sorted({row[column] or "Unknown" for row in training_rows})
        for column in CATEGORICAL_COLUMNS
    }
    return {
        "medians": medians,
        "means": means,
        "stds": stds,
        "categories": categories,
    }


def transform_rows(data_rows, params):
    """用训练集参数转换训练集、验证集或测试集。"""
    numeric = numeric_array(data_rows)

    # 规则 5：填补前记录年龄原本是否缺失。
    age_missing = np.isnan(numeric[:, 0]).astype(float)

    # 使用训练集的中位数填补，不重新计算。
    numeric = np.where(np.isnan(numeric), params["medians"], numeric)

    # 规则 6：提取是否独自乘船。
    is_alone = ((numeric[:, 2] + numeric[:, 3]) == 0).astype(float)

    # 规则 7：Fare 做 log1p；四个数值特征随后做标准化。
    numeric[:, 1] = np.log1p(numeric[:, 1])
    numeric = (numeric - params["means"]) / params["stds"]

    # 规则 8：Pclass、Sex、Embarked 独热编码。
    # 每列省去一个基准类别；0/1 特征不标准化。
    categorical = np.array([
        [
            float((row[column] or "Unknown") == category)
            for column in CATEGORICAL_COLUMNS
            for category in params["categories"][column][1:]
        ]
        for row in data_rows
    ], dtype=float)

    # 规则 9：不使用缺失过多的 Cabin；Survived 只作为标签。
    # 第一列是截距项，供后续手写逻辑回归使用。
    return np.column_stack([
        np.ones(len(data_rows)),
        numeric,
        age_missing,
        is_alone,
        categorical,
    ])


preprocess_params = fit_preprocessor(cleaned_rows)
X_train = transform_rows(cleaned_rows, preprocess_params)
y_train = np.array(
    [int(row["Survived"]) for row in cleaned_rows],
    dtype=int,
)

feature_names = (
    ["Intercept", "Age_z", "LogFare_z", "SibSp_z", "Parch_z",
     "AgeMissing", "IsAlone"]
    + [
        f"{column}_{category}"
        for column in CATEGORICAL_COLUMNS
        for category in preprocess_params["categories"][column][1:]
    ]
)

def sigmoid(z):
    """将线性计算结果转换为生存概率。"""
    z = np.clip(z, -35, 35)  # 避免 exp 数值溢出
    return 1.0 / (1.0 + np.exp(-z))


def logistic_loss(X, y, weights):
    """计算整个训练集的平均二元交叉熵损失。"""
    logits = X @ weights
    return np.mean(np.logaddexp(0, logits) - y * logits)


def predict_proba(X, weights):
    """预测属于类别 1 的概率。"""
    return sigmoid(X @ weights)


def predict_label(X, weights):
    """以 0.5 为阈值，将概率转为 0/1 类别。"""
    return (predict_proba(X, weights) >= 0.5).astype(int)


def train_logistic_gd(
    X, y, method, learning_rate, epochs=300,
    mini_batch_size=32, random_seed=42
):
    """method 分别取 BGD、SGD、MBGD。"""
    rng = np.random.default_rng(random_seed)
    sample_count, feature_count = X.shape
    weights = np.zeros(feature_count, dtype=float)

    # 第一步：记录训练开始时的损失和时间。
    start_time = time.perf_counter()
    elapsed_seconds = [0.0]
    losses = [logistic_loss(X, y, weights)]

    for epoch in range(epochs):
        # 第二步：每一轮打乱样本顺序。
        order = rng.permutation(sample_count)

        # 第三步：通过每次使用的样本数量区分三种梯度下降。
        if method == "BGD":
            batch_size = sample_count       # 批量梯度下降
        elif method == "SGD":
            batch_size = 1                  # 随机梯度下降
        elif method == "MBGD":
            batch_size = mini_batch_size    # 小批量梯度下降
        else:
            raise ValueError("method 必须是 BGD、SGD 或 MBGD")

        for start in range(0, sample_count, batch_size):
            indices = order[start:start + batch_size]
            batch_X = X[indices]
            batch_y = y[indices]

            # 第四步：计算当前批次的预测概率和损失梯度。
            probabilities = predict_proba(batch_X, weights)
            gradient = batch_X.T @ (probabilities - batch_y) / len(indices)

            # 第五步：沿梯度的反方向更新模型参数。
            weights -= learning_rate * gradient

        # 第六步：每轮结束后记录完整训练集的损失及经过时间。
        losses.append(logistic_loss(X, y, weights))
        elapsed_seconds.append(time.perf_counter() - start_time)

    return {
        "weights": weights,
        "losses": np.array(losses),
        "elapsed_seconds": np.array(elapsed_seconds),
    }


# 第七步：在完整训练集上分别训练三种实现。
learning_rates = {"BGD": 0.10, "SGD": 0.01, "MBGD": 0.05}
epochs_by_method = {"BGD": 1000, "SGD": 300, "MBGD": 600}
histories = {}

for method in ("BGD", "SGD", "MBGD"):
    histories[method] = train_logistic_gd(
        X_train,
        y_train,
        method=method,
        learning_rate=learning_rates[method],
        epochs=epochs_by_method[method],  # 按方法选择训练轮数
        mini_batch_size=32,
        random_seed=42,
    )

    train_predictions = predict_label(
        X_train, histories[method]["weights"]
    )
    train_accuracy = np.mean(train_predictions == y_train)

    print(
        f"{method}: "
        f"训练损失={histories[method]['losses'][-1]:.4f}, "
        f"训练准确率={train_accuracy:.4f}, "
        f"耗时={histories[method]['elapsed_seconds'][-1]:.3f} 秒"
    )

if args.plot:
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(9, 5))
    
    # 将三种方法的“经过时间—训练损失”画在同一张图上。
    for method in ("BGD", "SGD", "MBGD"):
        plt.plot(
            histories[method]["elapsed_seconds"],
            histories[method]["losses"],
            label=method,
        )
    
    plt.xlabel("Elapsed time (seconds)")
    plt.ylabel("Training cross-entropy loss")
    plt.title("Logistic regression: loss versus time")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out / "loss.png", dpi=150)

# 第 1 步：定位测试集和提交格式样例。
TEST_INPUT = INPUT.with_name("titanic_student_test_polluted.csv")
SAMPLE_PATH = INPUT.with_name("submit_sample.txt")


def clean_test_row(original):
    """使用与训练集相同的规则清洗一条测试记录。"""

    # 第 2 步：去除首尾空格，统一类别的写法。
    row = {column: value.strip() for column, value in original.items()}

    row["Pclass"] = {
        "1": "1", "first": "1",
        "2": "2", "second": "2",
        "3": "3", "third": "3",
    }.get(row["Pclass"].lower(), "")

    row["Sex"] = {
        "male": "male", "man": "male",
        "female": "female", "woman": "female", "f": "female",
    }.get(row["Sex"].lower(), "")

    row["Embarked"] = {
        "s": "S", "southampton": "S",
        "c": "C", "cherbourg": "C",
        "q": "Q", "queenstown": "Q",
    }.get(row["Embarked"].lower(), "")

    # 第 3 步：沿用训练集的数值清洗规则；无效值置空。
    age = to_decimal(row["Age"])
    if age is None or not 0 <= age <= 120:
        row["Age"] = ""

    fare = to_decimal(row["Fare"])
    if fare is None or not 0 <= fare < 1000:
        row["Fare"] = ""

    for column, upper in (("SibSp", 8), ("Parch", 6)):
        number = to_decimal(row[column])
        if (
            number is None
            or number != number.to_integral_value()
            or not 0 <= number <= upper
        ):
            row[column] = ""
        else:
            row[column] = str(int(number))

    return row


# 第 4 步：读取并清洗测试集，保持原来的行顺序。
with TEST_INPUT.open("r", encoding="utf-8-sig", newline="") as source:
    reader = csv.DictReader(source)
    test_rows = [clean_test_row(row) for row in reader]

# 第 5 步：使用训练集得到的填补值、标准化参数和类别进行转换。
# 这里不要再次调用 fit_preprocessor，否则测试集特征的处理方式会改变。
X_test = transform_rows(test_rows, preprocess_params)

# 第 6 步：核对测试集行数和特征列数。
assert len(X_test) == 446
if SAMPLE_PATH.is_file():
    sample_lines = SAMPLE_PATH.read_text(encoding="utf-8-sig").splitlines()
    assert len(X_test) == len(sample_lines)
assert X_test.shape[1] == X_train.shape[1]

# 第 7 步：分别使用三种训练方法得到的模型预测。
for method in ("BGD", "SGD", "MBGD"):
    weights = histories[method]["weights"]
    predictions = predict_label(X_test, weights)

    # 第 8 步：按样例格式保存：无表头，每行一个 0 或 1。
    output_path = args.out / f"submission_{method}.txt"
    with output_path.open("w", encoding="utf-8", newline="") as target:
        for label in predictions:
            target.write(f"{int(label)}\r\n")

    print(f"{method}: 已生成 {output_path}，共 {len(predictions)} 行")

# 补充实验。用原有预处理和训练函数重建分层五折。
rng = np.random.default_rng(42)
parts = [np.array_split(rng.permutation(np.where(y_train == i)[0]), 5) for i in (0, 1)]
oof = {k: np.full(len(y_train), np.nan) for k in learning_rates}
for j in range(5):
    val = np.concatenate([parts[0][j], parts[1][4-j]])
    tr = np.setdiff1d(np.arange(len(y_train)), val)
    X = transform_rows(cleaned_rows, fit_preprocessor([cleaned_rows[i] for i in tr]))
    for k, rate in learning_rates.items():
        fit = train_logistic_gd(X[tr], y_train[tr], k, rate, epochs_by_method[k])
        oof[k][val] = X[val] @ fit['weights']
        print(k, 'fold', j+1, 'accuracy', np.mean((oof[k][val]>=0) == y_train[val]))

def report(k, y, label):
    assert len(y)==len(label) and set(label)<={0,1}
    tn,fp,fn,tp=[int(np.sum((y==i)&(label==j))) for i in [0,1] for j in [0,1]]
    print(k, 'TN FP FN TP', tn,fp,fn,tp,'correct',tn+tp,'accuracy',(tn+tp)/len(y),'recall',tp/(fn+tp))
for k,z in oof.items():
    assert np.isfinite(z).all()
    report('validation '+k, y_train, (z>=0).astype(int))
    print('loss',np.mean(np.logaddexp(0,z)-y_train*z))

if args.truth:
    source = args.truth.with_name(TEST_INPUT.name)
    if source.exists() and source.read_bytes()!=TEST_INPUT.read_bytes():
        raise ValueError('两个实验的测试文件不同，请先核实行序')
    with args.truth.open(encoding="utf-8-sig") as f:
        y = np.array([int(r["Survived"]) for r in csv.DictReader(f)])
    assert len(y)==446 and set(y)=={0,1}
    for k,h in histories.items():
        report(k, y, predict_label(X_test, h["weights"]))
    w=histories["SGD"]["weights"]
    p=predict_proba(X_test,w)
    base=(p>=.5).astype(int)
    if args.tuned:
        final=np.loadtxt(args.tuned,dtype=int,encoding="utf-8-sig")
        report("submitted",y,final)
        for i in np.flatnonzero(final!=base):
            print("row, base prob, submitted, truth", i+1, p[i],final[i],y[i])
    with TEST_INPUT.open(encoding="utf-8-sig") as f:
        raw=list(csv.DictReader(f))
    changed=[dict(r) for r in test_rows]
    ix=[i for i,row in enumerate(raw) if row['Sex'].strip().lower()=='m']
    for i in ix:
        changed[i]['Sex']='male'
    corrected=predict_proba(transform_rows(changed,preprocess_params),w)
    print("M", np.array(ix)+1,p[ix],corrected[ix])
    report("SGD + M",y,(corrected>=.5).astype(int))
