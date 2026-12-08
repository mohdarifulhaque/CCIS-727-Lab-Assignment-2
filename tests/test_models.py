import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from ariful_haque_cv_benchmarking.classical_models import MODEL_SLUGS, build_classical_models, describe_estimator
from ariful_haque_cv_benchmarking.neural_models import CNNClassifier, SimpleCNN


def test_six_required_models_named():
    assert list(MODEL_SLUGS) == ["Logistic Regression", "Decision Tree", "Random Forest",
                                 "SVM", "Neural Network", "Simple CNN"]
    assert list(build_classical_models()) == list(MODEL_SLUGS)[:5]


def test_scaled_models_use_pipeline_with_scaler():
    models = build_classical_models()
    for name in ("Logistic Regression", "SVM", "Neural Network"):
        assert isinstance(models[name], Pipeline)
        assert isinstance(models[name].steps[0][1], StandardScaler)
    assert models["Decision Tree"].random_state == 42
    assert models["Random Forest"].n_estimators == 200
    assert models["SVM"].named_steps["classifier"].kernel == "rbf"
    assert models["Neural Network"].named_steps["classifier"].hidden_layer_sizes == (128, 64)
    assert describe_estimator(models["SVM"])["type"] == "Pipeline"


def test_scaler_is_fit_on_training_data_only():
    rng = np.random.default_rng(0)
    X_tr, y_tr = rng.random((40, 10)), np.repeat([0, 1], 20)
    model = build_classical_models()["Logistic Regression"].fit(X_tr, y_tr)
    assert np.allclose(model.named_steps["scaler"].mean_, X_tr.mean(axis=0))


def test_cnn_architecture_matches_specification():
    net = SimpleCNN(in_channels=3, n_classes=5)
    layers = list(net.features) + list(net.classifier)
    convs = [l for l in layers if isinstance(l, nn.Conv2d)]
    assert [c.out_channels for c in convs] == [32, 64]
    assert all(c.kernel_size == (3, 3) for c in convs)
    assert sum(isinstance(l, nn.MaxPool2d) for l in layers) == 2
    dense = [l for l in layers if isinstance(l, nn.Linear)]
    assert [d.out_features for d in dense] == [128, 5]
    assert [l.p for l in layers if isinstance(l, nn.Dropout)] == [0.30]
    import torch
    assert net(torch.zeros(2, 3, 64, 64)).shape == (2, 5)


def test_cnn_fit_predict_and_config():
    rng = np.random.default_rng(0)
    X = rng.random((40, 64, 64, 1)).astype(np.float32)
    y = np.repeat([0, 1], 20)
    X[y == 1] += 0.5
    X = np.clip(X, 0, 1)
    clf = CNNClassifier(n_classes=2).fit(X, y)
    pred = clf.predict(X)
    proba = clf.predict_proba(X)
    assert pred.shape == (40,) and proba.shape == (40, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert 1 <= clf.epochs_trained_ <= 20
    cfg = clf.get_config()
    assert cfg["optimizer"] == "Adam" and cfg["batch_size"] == 32
    assert cfg["early_stopping_patience"] == 3 and cfg["pretrained"] is False


def test_cnn_is_reproducible():
    rng = np.random.default_rng(1)
    X = rng.random((30, 64, 64, 3)).astype(np.float32)
    y = np.repeat([0, 1, 2], 10)
    p1 = CNNClassifier(3).fit(X, y).predict_proba(X)
    p2 = CNNClassifier(3).fit(X, y).predict_proba(X)
    assert np.allclose(p1, p2)
