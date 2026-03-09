import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier

df = pd.read_csv("/content/DefectPred.csv")

print("Dataset Shape:", df.shape)


y = df["Defect"]
X = df.drop(columns=["Defect"])


leak_cols = ["b", "e", "v", "d", "t"]
X = X.drop(columns=[c for c in leak_cols if c in X.columns])


print("Final Features:", X.columns.tolist())


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


pipeline = Pipeline([

    ("smote", SMOTE(random_state=42)),

    ("scaler", StandardScaler()),

    ("model", XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42
    ))
])


param_grid = {
    "model__n_estimators": [200, 400],
    "model__max_depth": [4, 6],
    "model__learning_rate": [0.05, 0.1],
    "model__subsample": [0.8],
    "model__colsample_bytree": [0.8]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train, y_train)

print("Best Params:", grid.best_params_)
print("Best CV AUC:", grid.best_score_)


best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("Test AUC:", roc_auc_score(y_test, y_prob))
print(classification_report(y_test, y_pred))


joblib.dump(best_model, "model.pkl")
joblib.dump(X.columns.tolist(), "columns.pkl")

print("Model saved successfully!")
