"""The three reliability methods. For each scored photo every method returns a score in 0-1, where higher
means the classifier's prediction is more likely correct.

  baseline  the classifier's top softmax probability: the top1_prob text of contract 1, copied unchanged,
            because the contract-2 validator compares the two exactly
  lr        logistic regression (L2-regularised) on the model inputs (data.model_inputs)
  mlp       a small multi-layer perceptron on the model inputs

Training protocol for lr and mlp, all of it inside the training rows:
  * one pipeline per configuration: standardisation (fitted on the rows it is trained on) -> estimator;
  * hyperparameters are chosen by grid search over stratified folds of the training rows
    (make_folds; the same fold assignment for every trained configuration), then the selected
    pipeline is refitted on all training rows;
  * the MLP's early stopping holds out part of whatever rows it is fitted on, never other data.
Both input sets of a model use the same rows, folds, seed and search grid. Labels of team_dev and team_final
photos are never used for training or selection.

Estimator settings, search grids, the number of folds, the selection metric and the seeds come from the run
config. scikit-learn is imported inside the functions that need it, so the baseline runs without it."""
import warnings

import numpy as np

METHODS = ("baseline", "lr", "mlp")
TRAINED_METHODS = ("lr", "mlp")


def baseline_scores(run, row_indices):
    """Baseline scores for the given rows: each row's top1_prob text, unchanged."""
    return [run.rows[i]["top1_prob"] for i in row_indices]


# Approved limitation (row-based CV, 2026-12-07): the gsd_test training rows carry no physical_item_id, so the
# folds and the MLP's internal early-stopping split are over rows; photos of one object may fall on both sides.
FOLDS_NOTE = ("stratified on correct/wrong over training rows; not grouped by physical item (gsd_test rows carry "
              "no physical_item_id), so photos of one object may fall in different folds")
EARLY_STOPPING_NOTE = ("row-level random split of each fit's training rows (scikit-learn validation_fraction, "
                       "stratified on correct/wrong); not grouped by physical item")


def make_folds(targets, n_folds, seed):
    """Stratified fold assignment (fold number per training row), shared by every trained configuration."""
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray(targets, dtype=np.int64)
    counts = np.bincount(y, minlength=2)
    if n_folds < 2 or counts.min() < n_folds:
        raise ValueError(f"{n_folds}-fold stratified cross-validation needs at least {n_folds} correct and "
                         f"{n_folds} wrong predictions among the training rows "
                         f"(found {counts[1]} correct, {counts[0]} wrong)")
    folds = np.full(len(y), -1, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, held_out) in enumerate(splitter.split(np.zeros((len(y), 1)), y)):
        folds[held_out] = k
    return folds


def _estimator(method, params, seed):
    if "random_state" in params:
        raise ValueError("estimator settings must not set random_state; seeds come from the config's seeds")
    if method == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**params, random_state=seed)
    if method == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(**params, random_state=seed)
    raise ValueError(f"method {method!r} is not trained; expected one of {TRAINED_METHODS}")


def _plain(params):
    return {k.removeprefix("model__"): v for k, v in params.items()}


def fit_predictor(method, X, y, folds, estimator_params, search_grid, selection_metric, seed):
    """Fit one trained configuration (see the module docstring) and return (model, record).

    `record` lists every candidate's mean and standard deviation of the selection metric over the folds,
    the selected hyperparameters, any warnings raised while fitting and, for the MLP, the number of epochs
    (n_iter_) the selected model ran when refitted on all training rows."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import GridSearchCV, PredefinedSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipeline = Pipeline([("scale", StandardScaler()), ("model", _estimator(method, estimator_params, seed))])
    grid = {f"model__{name}": list(values) for name, values in search_grid.items()}
    search = GridSearchCV(pipeline, grid, scoring=selection_metric, cv=PredefinedSplit(folds), refit=True,
                          error_score="raise")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(X, y)
    res = search.cv_results_
    record = {"selection_metric": selection_metric,
              "candidates": [{"params": _plain(p), "mean_cv_score": float(m), "std_cv_score": float(s)}
                             for p, m, s in zip(res["params"], res["mean_test_score"], res["std_test_score"])],
              "selected_params": _plain(search.best_params_),
              "selected_mean_cv_score": float(search.best_score_),
              "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
              "other_warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught
                                        if not issubclass(w.category, ConvergenceWarning)})}
    if method == "mlp":                     # epochs the selected MLP actually ran when refitted on all rows
        record["selected_n_iter"] = int(search.best_estimator_.named_steps["model"].n_iter_)
        if estimator_params.get("early_stopping"):
            record["early_stopping_validation"] = EARLY_STOPPING_NOTE
    return search.best_estimator_, record


def predict_scores(model, X):
    """Probability that the classifier's prediction is correct: 0-1, higher = more likely correct."""
    proba = model.predict_proba(X)
    p = np.asarray(proba[:, list(model.classes_).index(1)], dtype=np.float64)
    if not np.all(np.isfinite(p)) or p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("predicted probabilities are not all finite values in 0-1")
    return p
