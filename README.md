# Logistic Regression for SMS Spam Classification — with a class-imbalance study

Undergraduate research project, Southwest Jiaotong University.
Logistic regression implemented from scratch — gradient descent, a hand-written cost function with L2
and optional class weights — rather than a call to `sklearn.linear_model`.

---

## Why accuracy is the wrong headline here

The SMS Spam Collection is **5,572 messages: 4,825 ham and 747 spam — spam is 13.4% of the data.**

A classifier that labels every message "ham" scores **86.6% accuracy** while catching zero spam. So the
96% figure often quoted for this dataset is roughly nine points above a model that does nothing. What
actually matters is recall on the minority class and what it costs in precision, which is what the four
evaluation scripts explore.

## What is in `code/`

| Script | What it varies |
|---|---|
| `模型评估（默认参数）.py` | baseline — unweighted logistic regression, default hyper-parameters |
| `模型评估（超参数搜索）.py` | grid search over regularisation strength and learning rate, 5-fold CV |
| `搜寻最优学习率.py` | learning-rate sweep for the gradient-descent solver |
| `模型评估（增加样本权重）.py` | sample weighting |
| `模型评估（按照样本数调整餐数）.py` | **balanced class weights**, computed as `w_c = n / (2·n_c)` |

The last one is the substantive experiment: the weighted cost is

```
J(θ) = -(1/n) Σ w_yᵢ · [ yᵢ log h(xᵢ) + (1-yᵢ) log(1-h(xᵢ)) ] + (λ/2n)‖θ‖²
```

with `w_c = n / (2·n_c)`, so the 747 spam messages carry the same aggregate weight as the 4,825 ham
messages. This is the same reweighting `sklearn`'s `class_weight='balanced'` applies, written out here
so the effect on the gradient is visible.

## Pipeline

```
spam.csv  →  NLTK tokenisation / stopword removal  →  TF-IDF sparse matrix
          →  logistic regression (batch gradient descent, L2, optional class weights)
          →  accuracy · precision · recall · F1 · ROC · precision-recall curve
```

Reporting the precision-recall curve alongside ROC is deliberate: on a 13.4%-positive dataset the ROC
curve is optimistic, because the large true-negative count flatters the false-positive rate.

## Repository layout

```
code/            five training and evaluation scripts (see table above)
Data/spam.csv    SMS Spam Collection, 5,572 labelled messages
figure/          ROC, precision-recall and diagnostic plots
Final Thesis/    full write-up (PDF + DOCX)
References/      prior work consulted
```

## Running it

```bash
pip install nltk scikit-learn pandas numpy matplotlib seaborn
python code/NLTK下载.py            # one-off: fetch the NLTK corpora
python "code/模型评估（默认参数）.py"
```

Script filenames are in Chinese; the table above maps them. The full write-up is in Chinese.

## Limitations

- Single public dataset, single language. Nothing here transfers to a deployed spam filter, where the
  adversary adapts and the base rate moves.
- TF-IDF over unigrams discards word order entirely, which is most of what makes a message read as spam
  to a human.
- The class-weight comparison is reported on one train/test split; a repeated-split or nested-CV design
  would give error bars on the recall gain.

---

*Author: Jiawei Li (李嘉伟) · [github.com/yolowinnn](https://github.com/yolowinnn)*
