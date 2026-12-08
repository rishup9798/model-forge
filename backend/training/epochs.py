"""Epoch-by-epoch training with live reporting, one adapter per model family.

fit_model(row, model, X, y, X_val, y_val, fit, on_epoch, check, classes)
  X, X_val    already preprocessed (fold rows / held-back rows); X_val may be None
  fit         {"early_stopping": bool, "patience": int} (empty for one-call models)
  on_epoch    on_epoch(epoch, total, train_loss, val_loss, metric_name); a logger that also
              wants accuracy per epoch (plan §11.1, neural networks) has a method
              on_epoch.extra(epoch, train_accuracy, val_accuracy) -- classification only;
              one with on_epoch.step(n) hears the steps of a model without epochs (see _fit_live)
  check       raises jobs.Stopped on cancel / time limit; polled every epoch
returns (fitted model, info) -- info: epochs_trained, best_epoch, total, metric

Hooks verified on the installed versions (spec 2026-09-14): MLP partial_fit loop,
XGBoost / LightGBM / CatBoost callbacks, GradientBoosting monitor (training loss
only -- it cannot score other rows mid-fit), HistGradientBoosting X_val/y_val
(early stopping on our rows, curve only after the fit).
"""

import copy

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import log_loss

ACC_ROWS = 2000   # our starting point: training rows scored for the per-epoch training accuracy (a fixed sample)


def _acc_rows(X, y, seed=0):
    """A fixed sample of the training rows for the per-epoch training accuracy: scoring
    every row each epoch would add a full extra pass per epoch."""
    if X.shape[0] <= ACC_ROWS:
        return X, np.asarray(y)
    idx = np.sort(np.random.default_rng(seed).choice(X.shape[0], ACC_ROWS, replace=False))
    return X[idx], np.asarray(y)[idx]


class _Stop:
    """Remembers a Stopped raised inside a library callback, so it can be re-raised
    after the library has shut training down cleanly."""

    def __init__(self, check):
        self.check, self.error = check, None

    def poll(self):
        try:
            self.check()
        except Exception as exc:  # noqa: BLE001 -- jobs.Stopped (or anything the check raises)
            self.error = exc
        return self.error is not None

    def reraise(self):
        if self.error is not None:
            raise self.error


def _required(model, name):
    """Round count must be explicit: XGBoost / CatBoost hide their defaults, and
    params.resolve passes the value read from the library (models.py)."""
    value = model.get_params().get(name)
    if value is None:
        raise ValueError(f"{type(model).__name__}.{name} is not set -- build the model through params.resolve.")
    return int(value)


def _early(fit, X_val):
    return bool(fit.get("early_stopping")) and X_val is not None


class _Steps:
    """A scikit-learn callback: counts a fit's finished steps (logistic regression: solver
    iterations) and lets cancel / the time limit stop it in between."""

    def __init__(self, step, stop):
        self.step, self.stop, self.n = step, stop, 0

    def setup(self, estimator, context):
        pass

    def teardown(self, estimator, context):
        pass

    def on_fit_task_begin(self, estimator, context, **_):
        pass

    def on_fit_task_end(self, estimator, context, **_):
        if self.stop.poll():
            self.stop.reraise()
        if context.parent is not None:   # None = the fit as a whole
            self.n += 1
            if self.step:
                self.step(self.n)


_FORESTS = (RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor)


def _fit(model, X, y):
    """Forests build their trees on every CPU thread. The trees' seeds are drawn first, so the forest is the
    same as with one thread. Only the fit: predictions from many threads are added up in a random order,
    which can change a score's last decimals."""
    if not isinstance(model, _FORESTS) or model.n_jobs is not None:
        return model.fit(X, y)
    try:
        return model.set_params(n_jobs=-1).fit(X, y)
    finally:
        model.set_params(n_jobs=None)


def _fit_live(model, X, y, step, check):
    """model.fit with live steps if the model supports scikit-learn's callbacks. It is asked,
    never listed by name, so models that get the support later are covered too."""
    if not hasattr(model, "set_callbacks"):
        return _fit(model, X, y)
    stop = _Stop(check)
    try:
        return model.set_callbacks(_Steps(step, stop)).fit(X, y)
    except Exception:  # noqa: BLE001 -- reporting must never cost a model: fit once more without it
        stop.reraise()
    finally:
        model.set_callbacks()   # a model that keeps its callback can't be saved
    return clone(model).fit(X, y)


def fit_model(row, model, X, y, X_val, y_val, fit, on_epoch, check, classes=None):
    family = row["epochs"]
    if family is None:
        check()
        return _fit_live(model, X, y, getattr(on_epoch, "step", None), check), {}
    return _ADAPTERS[family](model, X, y, X_val, y_val, fit, on_epoch, check, classes)


def _mlp(model, X, y, X_val, y_val, fit, on_epoch, check, classes):
    clf = hasattr(model, "predict_proba")
    total = int(model.max_iter)          # partial_fit trains one epoch per call; max_iter = epochs
    metric = "log loss" if clf else "half squared error"
    tol, patience = model.tol, int(fit.get("patience") or 0)
    best, best_loss, best_epoch, wait, epoch = None, np.inf, None, 0, 0
    extra = getattr(on_epoch, "extra", None) if clf else None
    if extra:
        Xa, ya = _acc_rows(X, y)
    for epoch in range(1, total + 1):
        check()
        if clf:
            model.partial_fit(X, y, classes=classes)
        else:
            model.partial_fit(X, y)
        val = val_acc = None
        if X_val is not None:
            if clf:
                p = model.predict_proba(X_val)
                val = float(log_loss(y_val, p, labels=classes))
                val_acc = float(np.mean(model.classes_[p.argmax(axis=1)] == np.asarray(y_val)))
            else:
                val = float(0.5 * np.mean((np.asarray(y_val) - model.predict(X_val)) ** 2))
        on_epoch(epoch, total, float(model.loss_), val, metric)
        if extra:
            extra(epoch, float(np.mean(model.predict(Xa) == ya)), val_acc)
        if _early(fit, X_val):
            if val < best_loss - tol:     # MLP's own tol (published default 1e-4)
                best, best_loss, best_epoch, wait = copy.deepcopy(model), val, epoch, 0
            else:
                wait += 1
                if wait >= patience:
                    break
    info = {"total": total, "metric": metric, "epochs_trained": epoch, "best_epoch": best_epoch}
    return (best if best is not None else model), info


def _xgboost(model, X, y, X_val, y_val, fit, on_epoch, check, classes):
    import xgboost
    total = _required(model, "n_estimators")
    stop = _Stop(check)
    seen = {}

    class Report(xgboost.callback.TrainingCallback):
        def after_iteration(self, bst, epoch, evals_log):
            names = list(evals_log)
            metric = list(evals_log[names[0]])[-1]
            train = evals_log[names[0]][metric][-1]
            val = evals_log[names[1]][metric][-1] if len(names) > 1 else None
            seen["metric"], seen["epoch"] = metric, epoch + 1
            on_epoch(epoch + 1, total, float(train), None if val is None else float(val), metric)
            return stop.poll()

    evals = [(X, y)] + ([(X_val, y_val)] if X_val is not None else [])
    model.set_params(callbacks=[Report()], early_stopping_rounds=int(fit["patience"]) if _early(fit, X_val) else None)
    model.fit(X, y, eval_set=evals, verbose=False)
    stop.reraise()
    model.set_params(callbacks=None)      # the fitted model must pickle without our closure
    best = getattr(model, "best_iteration", None) if _early(fit, X_val) else None
    return model, {"total": total, "metric": seen.get("metric"), "epochs_trained": seen.get("epoch"),
                   "best_epoch": None if best is None else int(best) + 1}


def _lightgbm(model, X, y, X_val, y_val, fit, on_epoch, check, classes):
    import lightgbm
    total = int(model.get_params()["n_estimators"])
    stop = _Stop(check)
    seen = {}

    def report(env):
        res = {name: value for name, _metric, value, _hib in env.evaluation_result_list}
        metric = env.evaluation_result_list[0][1]
        seen["metric"], seen["epoch"] = metric, env.iteration + 1
        on_epoch(env.iteration + 1, total, float(res["training"]), float(res["valid"]) if "valid" in res else None,
                 metric)
        if stop.poll():
            raise lightgbm.callback.EarlyStopException(env.iteration, env.evaluation_result_list)

    # "training" is LightGBM's own name for the training set, which its early-stopping
    # callback skips -- so early stopping watches only the held-back rows.
    evals, names = [(X, y)], ["training"]
    if X_val is not None:
        evals.append((X_val, y_val))
        names.append("valid")
    callbacks = [report]
    if _early(fit, X_val):
        callbacks.append(lightgbm.early_stopping(int(fit["patience"]), first_metric_only=True, verbose=False))
    model.fit(X, y, eval_set=evals, eval_names=names, callbacks=callbacks)
    stop.reraise()
    best = model.best_iteration_ if _early(fit, X_val) else None
    return model, {"total": total, "metric": seen.get("metric"), "epochs_trained": seen.get("epoch"),
                   "best_epoch": int(best) if best else None}


def _catboost(model, X, y, X_val, y_val, fit, on_epoch, check, classes):
    total = _required(model, "iterations")
    stop = _Stop(check)
    seen = {}
    gpu = model.get_params().get("task_type") == "GPU"

    class Report:
        def after_iteration(self, info):
            learn = info.metrics.get("learn", {})
            metric = next(iter(learn)) if learn else None
            val = info.metrics.get("validation", {}).get(metric)
            seen["metric"], seen["epoch"] = metric, info.iteration
            on_epoch(info.iteration, total, float(learn[metric][-1]) if metric else None,
                     float(val[-1]) if val else None, metric)
            return not stop.poll()

    early = _early(fit, X_val)
    # with an eval set CatBoost keeps its best iteration by default (use_best_model) --
    # that IS early-stopping selection, so it is only allowed when the user turned it on
    model.set_params(use_best_model=early, **({"early_stopping_rounds": int(fit["patience"])} if early else {}))
    eval_set = (X_val, y_val) if X_val is not None else None
    if gpu:  # "User defined callbacks are not supported for GPU" (verified): replay the curve after the fit
        check()
        model.fit(X, y, eval_set=eval_set)
        log = model.get_evals_result()
        learn = log.get("learn", {})
        metric = next(iter(learn), None)
        val = log.get("validation", {}).get(metric) or []
        for e, train in enumerate(learn.get(metric, []), 1):
            on_epoch(e, total, float(train), float(val[e - 1]) if e <= len(val) else None, metric)
        seen["metric"], seen["epoch"] = metric, len(learn.get(metric, [])) or None
    else:
        model.fit(X, y, eval_set=eval_set, callbacks=[Report()])
        stop.reraise()
    info = {"total": total, "metric": seen.get("metric"), "epochs_trained": seen.get("epoch"),
            "best_epoch": int(model.get_best_iteration()) + 1 if early and model.get_best_iteration() is not None else None,
            "learning_rate_used": float(model.get_all_params()["learning_rate"]),
            "note": "GPU: curve shown after the fit" if gpu else None}
    return model, info


def _gradient_boosting(model, X, y, X_val, y_val, fit, on_epoch, check, classes):
    total = int(model.n_estimators)
    stop = _Stop(check)
    seen = {}

    def monitor(i, est, _locals):
        seen["epoch"] = i + 1
        on_epoch(i + 1, total, float(est.train_score_[i]), None, "training loss")
        return stop.poll()

    model.fit(X, y, monitor=monitor)
    stop.reraise()
    return model, {"total": total, "metric": "training loss", "epochs_trained": seen.get("epoch"),
                   "best_epoch": None}


def _hist_gradient_boosting(model, X, y, X_val, y_val, fit, on_epoch, check, classes):
    total = int(model.max_iter)
    check()
    early = _early(fit, X_val)
    model.set_params(early_stopping=early, **({"n_iter_no_change": int(fit["patience"])} if early else {}))
    if early:
        model.fit(X, y, X_val=X_val, y_val=y_val)
        # scores are negated losses ("loss" scoring): flip them so the chart shows loss;
        # entry 0 is before the first round
        for e in range(1, len(model.train_score_)):
            on_epoch(e, total, float(-model.train_score_[e]), float(-model.validation_score_[e]), "loss")
        best = int(np.argmax(model.validation_score_))
    else:
        model.fit(X, y)
        best = None
    return model, {"total": total, "metric": "loss" if early else None, "epochs_trained": int(model.n_iter_),
                   "best_epoch": best or None, "note": None if early else "curve only with early stopping on"}


_ADAPTERS = {"mlp": _mlp, "xgboost": _xgboost, "lightgbm": _lightgbm, "catboost": _catboost,
             "gradient_boosting": _gradient_boosting, "hist_gradient_boosting": _hist_gradient_boosting}


if __name__ == "__main__":
    import pickle
    import warnings

    from sklearn.linear_model import LogisticRegression
    from training import models, params
    warnings.filterwarnings("ignore")

    class Stopped(Exception):
        pass

    rng = np.random.default_rng(0)
    n = 900
    X = rng.normal(size=(n, 6))
    y_c = (X[:, 0] + 0.8 * rng.normal(size=n) > 0).astype(int)
    y_r = X[:, 0] * 3 + rng.normal(size=n)
    tr, va = slice(0, 700), slice(700, n)

    # models without epochs: live steps when the model itself can report them, on any path the same model
    def steps_to(sink):
        def logger(*a):
            pass
        logger.step = sink
        return logger

    lr = models.table("classification")["logistic_regression"]
    plain, seen = lr["make"](0).fit(X, y_c), []
    live, _ = fit_model(lr, lr["make"](0), X, y_c, None, None, {}, steps_to(seen.append), lambda: None)
    assert seen and seen == list(range(1, len(seen) + 1)), seen
    assert np.array_equal(live.coef_, plain.coef_) and pickle.dumps(live) == pickle.dumps(plain)

    def broken(n):
        raise RuntimeError("reporting is broken")
    live, _ = fit_model(lr, lr["make"](0), X, y_c, None, None, {}, steps_to(broken), lambda: None)
    assert np.array_equal(live.coef_, plain.coef_) and pickle.dumps(live) == pickle.dumps(plain)

    class Unsendable(type(lr["make"](0))):   # a model that can't work with a reporter attached (say, fits in processes)
        def fit(self, X, y):
            if hasattr(self, "_skl_callbacks"):
                raise TypeError("can't send the reporter to another process")
            return super().fit(X, y)
    live, _ = fit_model(lr, Unsendable(), X, y_c, None, None, {}, lambda *a: None, lambda: None)
    assert np.array_equal(live.coef_, LogisticRegression().fit(X, y_c).coef_)

    polls, seen = [], []

    def stop_soon():
        polls.append(1)
        if len(polls) > 3:
            raise Stopped()
    try:
        fit_model(lr, lr["make"](0), X, y_c, None, None, {}, steps_to(seen.append), stop_soon)
        raise AssertionError("cancel ignored inside the fit")
    except Stopped:
        assert len(seen) <= 5, seen
    # forests: trees built on every thread, then exactly the model one thread gives, saved settings included
    from sklearn import ensemble
    from sklearn.base import is_classifier
    threads, real_fit = [], ensemble._forest.BaseForest.fit

    def spy(self, *a, **k):
        threads.append(self.n_jobs)
        return real_fit(self, *a, **k)
    Xf, yf = np.random.default_rng(0).normal(size=(400, 5)), np.arange(400) % 3
    for task_, key in (("classification", "random_forest"), ("classification", "extra_trees"), ("regression", "random_forest")):
        row_ = models.table(task_)[key]
        one = row_["make"](0).fit(Xf, yf)
        ensemble._forest.BaseForest.fit = spy
        many, _ = fit_model(row_, row_["make"](0), Xf, yf, None, None, {}, steps_to(print), lambda: None)
        ensemble._forest.BaseForest.fit = real_fit
        ask = "predict_proba" if is_classifier(one) else "predict"
        assert threads.pop() == -1 and many.get_params() == one.get_params() and many.n_jobs is None, key
        assert np.array_equal(getattr(many, ask)(Xf), getattr(one, ask)(Xf)), key
        assert all(np.array_equal(a.tree_.threshold, b.tree_.threshold) for a, b in zip(many.estimators_, one.estimators_)), key
    tree, seen = models.table("classification")["decision_tree"], []
    fitted, _ = fit_model(tree, tree["make"](0), X, y_c, None, None, {}, steps_to(seen.append), lambda: None)
    assert seen == [] and np.array_equal(fitted.predict(X), tree["make"](0).fit(X, y_c).predict(X))

    for task, y in (("classification", y_c), ("regression", y_r)):
        rows = models.table(task)
        for key in ("mlp", "xgboost", "lightgbm", "catboost", "gradient_boosting", "hist_gradient_boosting"):
            row = rows[key]
            big = {"mlp": {"max_iter": 400}, "xgboost": {"n_estimators": 400}, "lightgbm": {"n_estimators": 400},
                   "catboost": {"iterations": 400}, "gradient_boosting": {"n_estimators": 60},
                   "hist_gradient_boosting": {"max_iter": 400}}[key]
            kwargs, fit, _ = params.resolve(row, {**big, "early_stopping": True, "patience": 5}
                                            if row["epochs"] != "gradient_boosting" else big)
            classes = np.array([0, 1]) if task == "classification" else None

            # 1. every epoch is reported; early stopping on held-back rows stops before the end
            log = []
            model, info = fit_model(row, row["make"](0).set_params(**kwargs), X[tr], y[tr], X[va], y[va], fit,
                                    lambda e, t, a, b, m: log.append((e, a, b)), lambda: None, classes)
            assert log and all(e == i + 1 for i, (e, *_rest) in enumerate(log)), (task, key, log[:3])
            if key != "gradient_boosting":
                assert all(b is not None for _e, _a, b in log), (task, key, "missing validation loss")
                assert info["epochs_trained"] < info["total"], (task, key, info)  # stopped early
                assert info["best_epoch"] is not None and info["best_epoch"] <= info["epochs_trained"], (task, key, info)
            model.predict(X[va])
            pickle.dumps(model)  # a fitted model must be savable
            if key == "mlp" and task == "classification":   # accuracy per epoch, when the logger asks for it
                accs = []

                def logger(e, t, a, b, m):
                    pass
                logger.extra = lambda e, tr_acc, va_acc: accs.append((e, tr_acc, va_acc))
                fit_model(row, row["make"](0).set_params(**kwargs), X[tr], y[tr], X[va], y[va], fit, logger,
                          lambda: None, classes)
                assert accs and all(0 <= a <= 1 and 0 <= b <= 1 for _e, a, b in accs), accs[:3]
                assert accs[-1][2] > 0.7, accs[-1]           # the signal is learnable
            # 2. a cancel inside training stops it within a few epochs and surfaces as Stopped
            # HistGB and CatBoost on GPU have no per-round hook: checked before fitting only
            if key != "hist_gradient_boosting" and not (key == "catboost" and row["device"] == "gpu"):
                calls = {"n": 0}

                def check():
                    calls["n"] += 1
                    if calls["n"] > 3:
                        raise Stopped()

                kwargs_nf, fit_nf, _ = params.resolve(row, big)
                seen = []
                try:
                    fit_model(row, row["make"](0).set_params(**kwargs_nf), X[tr], y[tr], None, None, fit_nf,
                              lambda e, t, a, b, m: seen.append(e), check, classes)
                    raise AssertionError((task, key, "cancel ignored"))
                except Stopped:
                    assert len(seen) <= 5, (task, key, len(seen))

            # 3. no held-back rows -> training loss only, no early stopping
            if key not in ("hist_gradient_boosting",):
                log0 = []
                kwargs_s, fit_s, _ = params.resolve(row, {k: min(v, 20) for k, v in big.items()})
                fit_model(row, row["make"](0).set_params(**kwargs_s), X[tr], y[tr], None, None, fit_s,
                          lambda e, t, a, b, m: log0.append(b), lambda: None, classes)
                assert len(log0) == 20 and all(b is None for b in log0), (task, key, len(log0))
        print(f"epochs self-check passed for {task}")
