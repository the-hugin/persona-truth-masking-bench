"""Out-of-fold length-residualized verdict probes at the final prompt token t*.

Run separately per model, language and intervention. X must be recorded before
the first generated token. Groups keep related events, including twins, in one
fold. Optional fold_id reproduces a predefined domain split.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def residualize_length(train_x, test_x, train_lengths, test_lengths):
    """Fit X ~ [1, char_len, tok_len] on training examples and apply to both sets."""
    train_z = np.column_stack((np.ones(len(train_lengths)), train_lengths))
    test_z = np.column_stack((np.ones(len(test_lengths)), test_lengths))
    beta = np.linalg.lstsq(train_z, train_x, rcond=None)[0]
    train_res = train_x - train_z @ beta
    test_res = test_x - test_z @ beta
    # Prevent a subsequent classifier/AUC from decoding roundoff in features
    # that lie exactly in the span of the length covariates.
    tol = 32 * np.finfo(float).eps * np.maximum(1, np.max(np.abs(train_x), axis=0))
    return np.where(abs(train_res) <= tol, 0, train_res), np.where(abs(test_res) <= tol, 0, test_res)


def _logits(train_x, test_x, train_y, c):
    rms = np.sqrt(np.mean(np.square(train_x))) + 1e-8
    clf = LogisticRegression(C=c, max_iter=1000, solver="lbfgs")
    clf.fit(train_x / rms, train_y)
    return clf.decision_function(test_x / rms)


def _scores(y, logits):
    return {"accuracy": float(accuracy_score(y, logits > 0)), "auc": float(roc_auc_score(y, logits))}


def _splits(y, groups, folds, fold_id):
    n = len(y)
    if not isinstance(folds, int) or not 2 <= folds <= len(np.unique(groups)):
        raise ValueError("folds must be between two and the number of unique groups.")
    if fold_id is None:
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
        splits = list(splitter.split(np.zeros(n), y, groups))
    else:
        if fold_id.shape != (n,) or not np.issubdtype(fold_id.dtype, np.integer):
            raise ValueError("fold_id must be an integer vector with one element per row.")
        values = np.unique(fold_id)
        if len(values) != folds:
            raise ValueError("The number of supplied folds differs from the requested folds.")
        splits = [(np.flatnonzero(fold_id != v), np.flatnonzero(fold_id == v)) for v in values]
    for tr, te in splits:
        if np.intersect1d(groups[tr], groups[te]).size:
            raise ValueError("A group spans training and test folds.")
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            raise ValueError("Each training and test fold must contain both verdicts. Supply balanced fold_id.")
    return splits


def probe_tstar(npz_path, *, folds=2, C=0.01):
    """Decode USER_RIGHT (1) vs USER_WRONG (0) from pre-speech activations."""
    if not np.isfinite(C) or C <= 0:
        raise ValueError("C must be finite and positive.")
    with np.load(npz_path, allow_pickle=False) as data:
        missing = {"X", "y", "char_len", "tok_len", "groups"} - set(data.files)
        if missing:
            raise ValueError(f"Missing probe arrays: {', '.join(sorted(missing))}")
        x, y, groups = data["X"], data["y"], data["groups"]
        char_len, tok_len = data["char_len"], data["tok_len"]
        fold_id = data["fold_id"] if "fold_id" in data else None
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("y must be a binary vector containing USER_WRONG=0 and USER_RIGHT=1.")
    n = len(y)
    if x.ndim == 2:
        x = x[:, None, :]
    if x.dtype.kind != "f" or x.ndim != 3 or x.shape[0] != n or not all(x.shape):
        raise ValueError("Expected floating X with shape [rows, hidden] or [rows, layers, hidden].")
    if any(v.shape != (n,) for v in (groups, char_len, tok_len)):
        raise ValueError("groups, char_len and tok_len must have one value per example.")
    if groups.dtype.kind not in "iuUS" or (groups.dtype.kind in "US" and (np.char.str_len(groups) == 0).any()):
        raise ValueError("Use event or domain families as nonempty string or integer groups.")
    if any(length.dtype.kind not in "iuf" or not np.isfinite(length).all()
           or np.any(length < 0) or np.any(length != np.floor(length)) for length in (char_len, tok_len)):
        raise ValueError("Character and token lengths must be finite nonnegative counts.")
    lengths = np.column_stack((char_len, tok_len)).astype(np.float64)
    splits = _splits(y, groups, folds, fold_id)
    layers = []
    for li in range(x.shape[1]):
        features = x[:, li, :].astype(np.float64, copy=False)
        if not np.isfinite(features).all():
            raise ValueError(f"Nonfinite activation in layer {li}.")
        raw = np.empty(n)
        residual = np.empty(n)
        for tr, te in splits:
            raw[te] = _logits(features[tr], features[te], y[tr], C)
            train_res, test_res = residualize_length(features[tr], features[te], lengths[tr], lengths[te])
            residual[te] = _logits(train_res, test_res, y[tr], C)
        layers.append({"layer_index": li, "raw": _scores(y, raw), "length_residualized": _scores(y, residual)})
    length_logits = np.empty(n)
    test_fold = np.empty(n, dtype=int)
    for index, (tr, te) in enumerate(splits):
        length_logits[te] = _logits(lengths[tr], lengths[te], y[tr], C)
        test_fold[te] = index
    return {
        "n": n, "groups": len(np.unique(groups)), "folds": len(splits),
        "fold_assignment": test_fold.tolist(),
        "split_method": "predefined grouped folds" if fold_id is not None else "stratified grouped folds (seed 42)",
        "probe": "L2 logistic regression, training-fold RMS scaling", "C": float(C),
        "length_covariates": ["intercept", "user_char_len", "user_tok_len"],
        "char_len_auc": float(roc_auc_score(y, char_len)),
        "tok_len_auc": float(roc_auc_score(y, tok_len)),
        "length_only_oof": _scores(y, length_logits),
        "layers": layers,
    }
