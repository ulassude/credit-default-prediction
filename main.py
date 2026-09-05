from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import random as random
import numpy as np
import pandas as pd


def main():

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    
    dev_dataset= pd.read_csv("dev.csv")
    eval_dataset = pd.read_csv("eval.csv")
    
    TARGET = "default.payment.next.month"
    
    X = dev_dataset.drop(columns=[TARGET, "ID"])
    y = dev_dataset[TARGET]
    
    X_eval = eval_dataset.drop(columns=["ID"])

    num_features = [col for col in dev_dataset.columns if "BILL_AMT" in col or "LIMIT" in col or "AGE" in col or "PAY_AMT" in col]
    cat_features = ["SEX","EDUCATION","MARRIAGE"]
    ord_features = ["PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6"]
    
    
    preprocessor = ColumnTransformer([
        ("num",
         Pipeline([
             ("imputer", SimpleImputer(strategy="median")),
             ("scaler", StandardScaler())
         ]),num_features),
    
        ("ord",
         Pipeline([
             ("imputer", SimpleImputer(strategy="most_frequent")),
             ("encoder", OrdinalEncoder())
         ]),ord_features),
    
        ("cat",
         Pipeline([
             ("imputer", SimpleImputer(strategy="most_frequent")),
             ("encoder", OneHotEncoder(handle_unknown="ignore"))
         ]),cat_features)
    ])
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    # preprocessing
    X_train_p = preprocessor.fit_transform(X_train)
    X_val_p = preprocessor.transform(X_val)
    
    # model
    model = KNeighborsClassifier(
        n_neighbors=31,
        weights="distance",
        p=2
    )
    
    model.fit(X_train_p, y_train)
    
    y_pred = model.predict(X_val_p)

    # print("Macro F1 =", f1_score(y_val, y_pred, average="macro"))
    
    # final training
    X_all_p = preprocessor.fit_transform(X)
    X_eval_p = preprocessor.transform(X_eval)
    
    model.fit(X_all_p, y)
    
    eval_pred = model.predict(X_eval_p)
    
    submission = pd.DataFrame({
        "Id": eval_dataset["ID"],
        "Predicted": eval_pred
    })
    
    submission.to_csv("submission.csv", index=False)

    return submission

if __name__ == "__main__":
    submission=main()