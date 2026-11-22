import numpy as np

from sklearn.ensemble import (
    RandomForestClassifier,
    IsolationForest,
)

from xgboost import XGBClassifier

from config import RANDOM_SEED


def create_models():

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),

        "IsolationForest": IsolationForest(
            n_estimators=200,
            max_samples=4096,
            contamination="auto",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }

    return models


def fit_model(name, model, X_train, y_train):

    if name == "IsolationForest":

        benign_mask = np.asarray(y_train) == 0

        model.fit(
            X_train.loc[benign_mask]
        )

    else:

        model.fit(
            X_train,
            y_train,
        )

    return model


def get_attack_scores(name, model, X):

    if name == "IsolationForest":

        return -model.score_samples(X)

    return model.predict_proba(X)[:, 1]