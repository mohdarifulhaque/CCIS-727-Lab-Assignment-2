"""The five flattened-feature classifiers.

Logistic Regression, SVM and the fully connected neural network are wrapped in
a ``Pipeline`` so their ``StandardScaler`` is fitted on the training data only
(it is fitted inside ``Pipeline.fit``, which only ever receives training data).
"""

from __future__ import annotations

from collections import OrderedDict

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ._config import RANDOM_SEED

MODEL_SLUGS = OrderedDict(
    [
        ("Logistic Regression", "logistic_regression"),
        ("Decision Tree", "decision_tree"),
        ("Random Forest", "random_forest"),
        ("SVM", "svm"),
        ("Neural Network", "neural_network"),
        ("Simple CNN", "simple_cnn"),
    ]
)


def _scaled(model) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("classifier", model)])


def build_classical_models(seed: int = RANDOM_SEED) -> "OrderedDict[str, object]":
    """Return fresh, unfitted estimators (identical configuration for every dataset)."""
    return OrderedDict(
        [
            ("Logistic Regression", _scaled(LogisticRegression(max_iter=1000, random_state=seed))),
            ("Decision Tree", DecisionTreeClassifier(random_state=seed)),
            ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)),
            ("SVM", _scaled(SVC(kernel="rbf", random_state=seed))),
            (
                "Neural Network",
                _scaled(
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        max_iter=100,
                        early_stopping=True,  # validation fraction is carved from TRAINING data
                        random_state=seed,
                    )
                ),
            ),
        ]
    )


def describe_estimator(est) -> dict:
    """JSON-friendly description of an estimator's effective configuration."""
    def _clean(params: dict) -> dict:
        out = {}
        for k, v in params.items():
            out[k] = v if isinstance(v, (int, float, str, bool, type(None), list, tuple)) else repr(v)
        return out

    if isinstance(est, Pipeline):
        return {
            "type": "Pipeline",
            "steps": [
                {"name": name, "class": type(step).__name__, "params": _clean(step.get_params(deep=False))}
                for name, step in est.steps
            ],
        }
    return {"type": type(est).__name__, "params": _clean(est.get_params(deep=False))}
