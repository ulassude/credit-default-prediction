# Credit Default Prediction with K-Nearest Neighbors

Predicts whether a credit card client will default on next month's payment, using a K-Nearest Neighbors (KNN) classifier with a separate preprocessing pipeline for each feature type.

The final model reaches a **Macro F1-score of 0.662** on a held-out validation set. The full write-up is in [credit_default_prediction.pdf](credit_default_prediction.pdf).

## Dataset

The data covers 30,000 credit card clients: demographics, repayment history, bill amounts and previous payments.

| File | Rows | Description |
|---|---|---|
| `dev.csv` | 24,000 | Labeled data for training and validation |
| `eval.csv` | 6,000 | Unlabeled data to predict |

The target is `default.payment.next.month` (1 = default). About 22% of the clients in `dev.csv` default, so the model is evaluated with Macro F1, which gives both classes equal weight.

## Approach

**Preprocessing**

| Type | Features | Steps |
|---|---|---|
| Numerical | `LIMIT_BAL`, `AGE`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6` | Median imputation, standardization |
| Ordinal | `PAY_0`, `PAY_2`–`PAY_6` | Most frequent imputation, ordinal encoding |
| Categorical | `SEX`, `EDUCATION`, `MARRIAGE` | Most frequent imputation, one-hot encoding |

**Hyperparameter tuning**

`GridSearchCV` with 5-fold cross-validation, scored on Macro F1:

| Hyperparameter | Values tested | Selected |
|---|---|---|
| Number of neighbors (`k`) | 3, 5, 7, 11, 15, 21, 31 | 31 |
| Weights | uniform, distance | distance |
| Distance (`p`) | 1 (Manhattan), 2 (Euclidean) | 2 |

## Results

| Evaluation | Macro F1 |
|---|---|
| 5-fold cross-validation (mean) | 0.667 |
| Validation set (stratified 80/20 split) | 0.662 |

![Best Macro F1-score for each number of neighbors](knn_macro_f1_vs_k.png)

Scores for every combination are in [grid_search_f1_results.csv](grid_search_f1_results.csv).

## How to run

Requires Python 3.

```bash
git clone https://github.com/ulassude/credit-default-prediction.git
cd credit-default-prediction
pip install numpy pandas scikit-learn
python main.py
```

The script trains the final model on all of `dev.csv` and writes the predictions for `eval.csv` to `submission.csv`. To see the validation score, uncomment the `print("Macro F1 =", ...)` line in `main.py`.

The grid search code is not included in this repository, only its results.

## Authors

Zeynep Sude Ulas and Cagla Unal, Politecnico di Torino

## Reference

Yeh, I.-C. and Lien, C.-H., "The Comparisons of Data Mining Techniques for the Predictive Accuracy of Probability of Default of Credit Card Clients," *Expert Systems with Applications*, 2009.
