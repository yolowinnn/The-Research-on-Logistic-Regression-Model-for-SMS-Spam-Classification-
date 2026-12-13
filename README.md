# SMS spam classification with logistic regression

**How much spam can a classifier catch without blocking legitimate messages?** This undergraduate study at Southwest Jiaotong University implements logistic regression in NumPy and examines how training choices affect that trade-off.

[Read the thesis in Chinese](Final%20Thesis/Research%20on%20Logistic%20Regression%20Model%20for%20SMS%20Spam%20Classification.pdf) · [Browse the experiments](code/) · [View the figures](figure/)

The [SMS Spam Collection](Data/spam.csv) contains 5,572 messages, including 747 spam messages and 4,825 legitimate ones. Calling every message legitimate gives **86.6% accuracy and 0% spam recall**. To understand a model’s errors, start with the spam row of its classification report and the false positives in its confusion matrix.

## Run the baseline

From the repository root, install the packages in a Python environment.

```bash
python -m pip install numpy pandas scikit-learn nltk matplotlib wordcloud tqdm
```

In the [baseline script](code/模型评估（默认参数）.py), replace the Windows-specific `file_path` assignment with the following lines. Apply the same change to any other experiment you run.

```python
from pathlib import Path
file_path = Path(__file__).resolve().parents[1] / "Data" / "spam.csv"
```

```bash
python "code/模型评估（默认参数）.py"
```

The scripts request NLTK’s `stopwords` data and display interactive plots. Close each plot to continue. The baseline prints a classification report and plots the training loss, confusion matrix, and ROC curve. The feature extractor uses scikit-learn’s built-in English stop words. [NLTK下载.py](code/NLTK下载.py) opens the optional NLTK downloader.

## How the experiments work

The scripts read the Latin-1 CSV, map `ham` to 0 and `spam` to 1, lowercase the messages, and remove digits and punctuation. They split the messages 80/20 with `random_state=42`, fit a unigram TF-IDF vocabulary on the training set, and convert the sparse features to dense arrays for batch gradient descent. The manual classifier uses a sigmoid and a 0.5 decision threshold.

| Experiment | What changes |
| --- | --- |
| [Baseline](code/模型评估（默认参数）.py) | Learning rate 0.01, 5,000 updates, no L2 penalty |
| [Learning rate](code/搜寻最优学习率.py) | Compares five rates by final training loss after 1,000 updates, then refits for 5,000 |
| [Grid search](code/模型评估（超参数搜索）.py) | Tests 27 combinations of learning rate, iteration count, and L2 penalty |
| [Fixed sample weights](code/模型评估（增加样本权重）.py) | Assigns weight 1 to legitimate messages and 4,825/747 to spam |
| [Balanced class weights](code/模型评估（按照样本数调整餐数）.py) | Computes weights from the class counts in the training split |

## Interpreting the results

**Precision** measures the share of flagged messages that are spam. **Recall** measures the share of actual spam caught. F1 summarizes both at a chosen threshold. A precision–recall curve would complement the ROC plots by showing how many flagged messages are legitimate as the threshold changes.

The grid search uses the same test split to select and report the best setting. For an independent estimate, tune on training folds, refit the vectorizer within each fold, and reserve the test split for one final evaluation. This study covers one English-language corpus. Unigrams omit word order, and the spam rate may differ in other settings.

<details>
<summary>Class weighting and implementation limits</summary>

For training size $n$ and class count $n_c$, the intended balanced weight is $w_c=n/(2n_c)$. Each class then contributes the same total weight. With $p_i=\sigma(x_i^\top\theta)$, the weighted objective, using the scripts’ L2 convention, is

$$
J(\theta) = -\frac{1}{n}\sum_i w_{y_i}\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]+\frac{\lambda}{2}\lVert\theta\rVert_2^2.
$$

Both weighting scripts are exploratory. The fixed-weight version multiplies a feature gradient by a vector indexed by all messages, so the dimensions can disagree. The balanced version scales the logged cost by the sum of weights while leaving the gradient unweighted. It also changes the L2 penalty from 0 to 0.1. To isolate weighting, keep the same regularization and apply each training example’s weight to its residual before multiplying by the transposed feature matrix.

</details>

## 中文摘要

用 NumPy 实现逻辑回归，研究学习率、L2 正则化和类别权重对垃圾短信识别的影响。样本中只有 13.4% 是垃圾短信，全部判为正常短信也能得到 86.6% 的准确率，却会漏掉所有垃圾短信。因此，评估时应同时看垃圾短信的召回率、精确率和正常短信的误判数。

运行前请按上文修改脚本中的数据路径。网格搜索使用了测试集选参，两份加权脚本仍需校正梯度计算，现有结果不足以单独判断类别加权的效果。

[论文与可编辑稿](Final%20Thesis/) · [参考文献](References/) · [实验图表](figure/)

**Jiawei Li (李嘉伟)** · [@yolowinnn](https://github.com/yolowinnn)
