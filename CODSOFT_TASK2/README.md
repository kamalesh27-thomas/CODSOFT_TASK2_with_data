# Credit Card Fraud Detection (CodSoft ML Internship, Task 2)

Classifies card transactions as fraudulent or legitimate.

## Dataset
[Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/kartik2112/fraud-detection), a simulated dataset.
Put `fraudTrain.csv` and `fraudTest.csv` in a `data/` folder.

## Approach
- Features: amount, hour, weekday, age, gender, city population, distance to merchant, category.
- Only 0.58% of training rows are fraud, so training keeps every fraud and 30 legitimate rows per fraud.
- Logistic Regression, Decision Tree and Random Forest are compared on the latest 20% of the training data.
- The model and decision threshold are chosen on validation data, then tested on `fraudTest.csv`.

## Results (Random Forest, test set)
| Precision | Recall | F1 | PR-AUC |
|---|---|---|---|
| 0.88 | 0.80 | 0.84 | 0.88 |

## Run
```bash
pip install -r requirements.txt
python train.py
python predict.py
```
