"""Regression model tuning. Put this module beside ``schemas.py``.

``fast`` uses compact GridSearchCV grids and three-fold cross-validation.
``full`` uses Optuna TPE Bayesian optimization, 300 trials per nonlinear model,
and ten-fold cross-validation.
The held-out test set is never used to select hyperparameters.
"""

from __future__ import annotations

import json
from typing import Any, Callable

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .schemas import ModelResult

try:
    import optuna
except ImportError:  # fast mode does not need Optuna
    optuna = None

try:
    from xgboost import XGBRegressor
except ImportError:  # reported in the XGBoost ModelResult
    XGBRegressor = None


SEED = 1412
FULL_TRIALS = 300
Log = Callable[[str, str, dict[str, Any] | None], None]


def _fast_specs(feature_count: int) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    max_features = max(1, min(14, feature_count))
    specs: dict[str, tuple[Any, dict[str, list[Any]]]] = {
        "Random Forest": (
            RandomForestRegressor(random_state=SEED),
            {
                "n_estimators": [100, 176],
                "max_depth": [None, 10],
                "max_features": ["sqrt", max_features],
                "min_samples_leaf": [1],
            },
        ),
        "GBRT": (
            GradientBoostingRegressor(random_state=SEED),
            {
                "n_estimators": [100, 250],
                "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1],
                "subsample": [0.7],
            },
        ),
        "Linear Regression": (LinearRegression(), {}),
        "MLP": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", MLPRegressor(random_state=SEED, max_iter=1200, early_stopping=False)),
            ]),
            {
                "model__hidden_layer_sizes": [(19,), (32,)],
                "model__activation": ["tanh", "relu"],
                "model__solver": ["lbfgs"],
                "model__alpha": [0.001],
            },
        ),
        "SVR": (
            Pipeline([("scaler", StandardScaler()), ("model", SVR())]),
            {
                "model__kernel": ["rbf"],
                "model__C": [10, 100],
                "model__epsilon": [0.05, 0.1],
                "model__gamma": ["scale", 0.01],
            },
        ),
    }
    if XGBRegressor is not None:
        specs["XGBoost"] = (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", XGBRegressor(
                    random_state=SEED,
                    # n_jobs=1,
                    objective="reg:squarederror",
                    eval_metric="rmse",
                )),
            ]),
            {
                "model__n_estimators": [100, 206],
                "model__max_depth": [3, 6],
                "model__learning_rate": [0.05, 0.1],
                "model__subsample": [0.7],
                "model__colsample_bytree": [0.9],
            },
        )
    return specs


def _candidate_count(grid: dict[str, list[Any]]) -> int:
    return int(np.prod([len(values) for values in grid.values()])) if grid else 1


def _full_estimator(name: str, trial: Any, feature_count: int) -> Any:
    """Sample the requested full search ranges and create a fresh estimator."""
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=trial.suggest_int("n_estimators", 10, 300),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            max_features=trial.suggest_int("max_features", 1, min(14, feature_count)),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 5),
            random_state=SEED,
            # n_jobs=-1,
        )
    if name == "GBRT":
        return GradientBoostingRegressor(
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.001, 0.1, log=True),
            n_estimators=trial.suggest_int("n_estimators", 10, 300),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 5),
            random_state=SEED,
        )
    if name == "XGBoost":
        if XGBRegressor is None:
            raise ImportError("完整模式的 XGBoost 需要安装 xgboost")
        model = XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.001, 0.1, log=True),
            n_estimators=trial.suggest_int("n_estimators", 10, 300),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            gamma=trial.suggest_float("gamma", 0.1, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
            random_state=SEED,
            # n_jobs=-1,
        )
        return Pipeline([("scaler", StandardScaler()), ("model", model)])
    if name == "SVR":
        kernel = trial.suggest_categorical("kernel", ["rbf", "linear"])
        c = trial.suggest_float("C", 1, 1000, log=True)
        epsilon = trial.suggest_float("epsilon", 0.01, 0.2)
        gamma = trial.suggest_float("gamma", 1e-3, 1.0, log=True) if kernel == "rbf" else "scale"
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR(kernel=kernel, C=c, epsilon=epsilon, gamma=gamma)),
        ])
    if name == "MLP":
        n_layers = trial.suggest_int("n_layers", 1, 2)
        hidden_layers = [trial.suggest_int("n_units_l0", 10, 50)]
        if n_layers == 2:
            hidden_layers.append(trial.suggest_int("n_units_l1", 5, 30))
        activation = trial.suggest_categorical("activation", ["relu", "tanh"])
        solver = trial.suggest_categorical("solver", ["adam", "lbfgs"])
        alpha = trial.suggest_float("alpha", 1e-5, 1e-2, log=True)
        learning_rate_init = (
            trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True)
            if solver == "adam" else 0.001
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(
                hidden_layer_sizes=tuple(hidden_layers),
                activation=activation,
                solver=solver,
                alpha=alpha,
                learning_rate_init=learning_rate_init,
                early_stopping=(solver == "adam"),
                max_iter=5000 if solver == "adam" else 2000,
                n_iter_no_change=20,
                random_state=SEED,
            )),
        ])
    raise ValueError(f"未知模型：{name}")


def _full_search(
    name: str, X_train: Any, y_train: Any, cv: KFold, feature_count: int, log: Log,
) -> tuple[Any, dict[str, Any]]:
    if optuna is None:
        raise ImportError("完整模式需要安装 optuna")

    def objective(trial: Any) -> float:
        estimator = _full_estimator(name, trial, feature_count)
        scores = cross_validate(
            estimator, X_train, y_train, cv=cv, scoring="neg_mean_squared_error", error_score="raise",
        )
        return float(np.mean(scores["test_score"]))

    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(
            n_startup_trials=30, n_ei_candidates=30, seed=SEED,
        ),
        direction="maximize",
    )

    def report_progress(study: Any, trial: Any) -> None:
        completed = trial.number + 1
        if completed == 1 or completed % 10 == 0 or completed == FULL_TRIALS:
            log("info", f"{name} 贝叶斯寻优：{completed}/{FULL_TRIALS} 次试验", {
                "stage": "tuning", "model": name, "completed_trials": completed,
                "total_trials": FULL_TRIALS,
            })

    study.optimize(objective, n_trials=FULL_TRIALS, callbacks=[report_progress])
    best = _full_estimator(name, optuna.trial.FixedTrial(study.best_params), feature_count)
    best.fit(X_train, y_train)
    return best, dict(study.best_params)


def tune_models(
    X: Any,
    y: Any,
    mode: str,
    log: Log,
) -> tuple[dict[str, Any], list[ModelResult]]:
    """Tune on the training split and evaluate each fitted model once on the test split."""
    if mode not in {"fast", "full"}:
        raise ValueError("mode 必须是 'fast' 或 'full'")
    if X.shape[1] < 1:
        raise ValueError("X 至少需要一个特征")

    test_size = 0.2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED,
    )
    if len(X_train) < 2:
        raise ValueError("训练集至少需要两个样本才能交叉验证")
    cv_folds = min(10 if mode == "full" else 3, len(X_train))
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=SEED)

    fast_specs = _fast_specs(X.shape[1]) if mode == "fast" else {}
    names = ["Random Forest", "GBRT", "Linear Regression", "MLP", "SVR", "XGBoost"]
    fitted: dict[str, Any] = {}
    results: list[ModelResult] = []

    for name in names:
        grid = fast_specs.get(name, (None, {}))[1]
        candidates = _candidate_count(grid) if mode == "fast" else (
            1 if name == "Linear Regression" else FULL_TRIALS
        )
        method = "网格搜索" if mode == "fast" else "贝叶斯寻优"
        log("info", f"开始 {name} {method}（{candidates} 组候选/次试验）", {
            "stage": "tuning", "model": name,
        })
        try:
            if name == "XGBoost" and XGBRegressor is None:
                raise ImportError("XGBoost 需要安装 xgboost")
            if name == "Linear Regression":
                best = LinearRegression().fit(X_train, y_train)
                params = best.get_params(deep=False)
            elif mode == "fast":
                estimator, grid = fast_specs[name]
                search = GridSearchCV(
                    estimator, grid, scoring="neg_mean_squared_error", cv=cv, error_score="raise",
                )
                search.fit(X_train, y_train)
                best, params = search.best_estimator_, search.best_params_
            else:
                best, params = _full_search(name, X_train, y_train, cv, X.shape[1], log)

            prediction = best.predict(X_test)
            mae = float(mean_absolute_error(y_test, prediction))
            rmse = float(mean_squared_error(y_test, prediction) ** 0.5)
            r2 = float(r2_score(y_test, prediction))
            fitted[name] = best
            result = ModelResult(
                name=name, success=True, best_params=params,
                mae=mae, rmse=rmse, r2=r2,
                train_samples=len(X_train), test_samples=len(X_test),
                test_size=test_size, cv_folds=cv_folds, search_candidates=candidates,
            )
            param_text = json.dumps(params, ensure_ascii=False, default=str, separators=(",", ":"))
            log("success", f"{name} 寻优完成：MAE={mae:.4f}，RMSE={rmse:.4f}，R2={r2:.4f}，最优参数={param_text}", {
                "stage": "tuning", "model": name, "best_params": params,
                "mae": mae, "rmse": rmse, "r2": r2,
            })
        except Exception as exc:
            result = ModelResult(
                name=name, success=False,
                train_samples=len(X_train), test_samples=len(X_test),
                test_size=test_size, cv_folds=cv_folds,
                search_candidates=candidates, error=str(exc),
            )
            log("error", f"{name} 寻优失败：{exc}", {"stage": "tuning", "model": name})
        results.append(result)

    return fitted, results


def model_params_for_analysis(fitted_models: dict[str, Any]) -> dict[str, dict[str, Any]]:
    params: dict[str, dict[str, Any]] = {}
    for name, estimator in fitted_models.items():
        model = estimator.named_steps["model"] if isinstance(estimator, Pipeline) else estimator
        params[name] = model.get_params(deep=False)
    return params
