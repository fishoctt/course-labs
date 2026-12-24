# 数据分析方法 · 四次实验

本仓库收录四次实验的 Python 代码、依赖清单和汇总结果。实验数据、教师评分标签、个人提交文件和预训练权重由运行者在本地提供。

| 实验 | 主要入口 | 主要结果 |
| --- | --- | --- |
| Titanic 逻辑回归 | [logistic.py](exp01/logistic.py) | BGD、SGD、MBGD 的五折验证准确率分别为 80.45%、80.22%、79.55% |
| KNN 与自建神经网络 | [titanic_exp2_cv.py](exp02/titanic_exp2_cv.py) | KNN 按五折结果选出 k = 11，平均准确率 79.78% |
| 长尾图像分类 | [CNN](exp03/cnn/experiment.py) · [CLIP](exp03/clip/run_clip.py) · [偏置校准](exp03/clip/clip_calibrate.py) | CNN V2 四折平均 Macro-F1 为 0.3768，CLIP V3 留出集 Macro-F1 为 0.6152 |
| 变压器油温预测 | [predict.py](exp04/predict.py) | 预测未来 96 小时，内部验证 MAE 为 0.6086 |

## 运行准备

以下命令在仓库根目录的 PowerShell 中执行。不同实验使用的库版本有差异，建议分别创建虚拟环境。安装依赖前，确认当前环境的 Python 版本适合对应实验。各实验的原始运行环境和复算说明见 [records](records/)。

将课程数据放到本地 `data/` 目录，或把命令中的输入路径改为实际位置。前两个实验使用同一批乘客，可以共用 `data/titanic/`。

```text
data/
├── titanic/
│   ├── titanic_student_train_polluted.csv
│   └── titanic_student_test_polluted.csv
├── student_package/
│   ├── train/  test/
│   ├── train.csv
│   ├── classes.csv
│   └── sample_submission.csv
├── clip_model/
│   ├── vision_model.onnx
│   ├── text_model.onnx
│   ├── preprocessor_config.json
│   └── tokenizer.json
└── oil/
    ├── train_x.npy
    ├── train_y.npy
    ├── test_x.npy
    └── sample_submission.csv
```

## 1　Titanic 数据处理与逻辑回归

原实验使用 Python 3.13.14。脚本依次执行异常值清洗、特征变换、三种梯度下降和分层五折验证。各折的预处理参数只用该折训练数据估计。

```powershell
python -m pip install -r exp01/requirements.txt
python exp01/logistic.py data/titanic --plot
```

清洗表、三份预测和损失曲线写入 `results/exp01/`。如果本地提供了 `submit_sample.txt`，程序还会核对模板行数。需要评分时追加 `--truth data/titanic/titanic_teacher_test_ground_truth.csv`。可同时用 `--tuned` 指定已有的调优版预测文件。该参数仅用于事后对比，原调优版的训练参数未完整留存。

## 2　KNN 与神经网络

使用 Python 3.13，KNN 比较 3、5、7、11 四个邻居数，NumPy 实现的神经网络比较四种学习率，均训练 500 轮。

```powershell
python -m pip install -r exp02/requirements.txt
python exp02/titanic_exp2_cv.py data/titanic
```

八组预测和训练曲线保存在 `results/exp02/predictions.csv` 和 `results/exp02/loss.png`。如输入目录中有 `titanic_teacher_test_ground_truth.csv`，程序将在全部预测完成后计算测试指标。运行时间受设备和负载影响，报告计时见 [原始日志](records/exp02.txt)。

## 3　长尾图像分类

### CNN 四折验证

原实验使用 Python 3.12 和 CPU 版 PyTorch。先用 `--audit` 核对文件、图像尺寸和编号。去掉该参数后训练三个版本，并对选出的版本进行全量训练。

```powershell
python -m pip install -r exp03/cnn/requirements.txt
$env:EXPERIMENT_DATA = 'data/student_package'
python exp03/cnn/experiment.py --audit
python exp03/cnn/experiment.py
python exp03/check_cnn.py
```

输出保存在 `exp03/cnn/results/`。核验脚本从折外预测重新计算 Macro-F1，并与 [CNN 存档指标](records/cnn_metrics.json) 对比。

### CLIP 特征提取与偏置校准

原实验使用 Python 3.13 和 ONNX Runtime 的 CPU 后端。按 [模型版本记录](exp03/clip/source.json) 准备 [CLIP ViT-B/32 模型文件](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523)。将模型中的两份 ONNX 文件与两个 JSON 配置文件放在 `data/clip_model/` 同一层。

```powershell
python -m pip install -r exp03/clip/requirements.txt
$env:EXPERIMENT_DATA = 'data/student_package'
$env:CLIP_MODEL_DIR = 'data/clip_model'
python exp03/clip/run_clip.py
python exp03/clip/clip_calibrate.py text_bias
python exp03/check_files.py data/student_package/sample_submission.csv exp03/outputs/submission_clip.csv exp03/outputs/submission_clip_text_bias.csv
```

[prepare.py](exp03/clip/prepare.py) 提供数据读取函数。运行后特征缓存与验证指标存入 `exp03/clip/clip_results/`，预测存入 `exp03/outputs/`。更换实验数据或权重时，请使用独立的缓存目录。文件核对脚本检查图像 ID、类别取值和不同预测间的差异，不能据此推算测试分数。

CNN 和 CLIP 使用不同验证划分，两个分数不直接用于计算性能提升。CLIP 的输出为模型直接预测，和最终提交的调整文件有差异。

## 4　变压器油温预测

原实验使用 Python 3.13 和 NumPy，按原顺序划分训练与验证数据。每条记录从独立的初值开始递推，使用本条记录的 168 行计划预测未来 96 小时。

```powershell
python -m pip install -r exp04/requirements.txt
python exp04/predict.py data/oil --out results/exp04/sample_submission.csv
```

程序核验模板表头、编号和输出维度。生成文件含 3389 行预测，每行含编号与 96 个油温值。验证结果见 [运行日志](records/exp04.txt)。

## 实验记录

[records](records/) 只保存汇总指标和运行日志。实验一的三种基础模型、实验二的八组分类结果、CLIP 校准输出及实验四的油温预测均已复核。CNN 使用历史折外预测重新计算评分。详见 [复算说明](records/recheck.txt)。
