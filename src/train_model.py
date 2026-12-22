from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import FunctionTransformer

from src.data_pipeline import OUTPUT_DIR, load_raw, write_governance_outputs, make_model_data


SEED = 42
TEST_SIZE = 0.2


def append_annual_mileage(values):
    values = np.asarray(values)
    age, odometer = values[:, 0], values[:, 1]
    return np.column_stack([age, odometer, odometer / np.maximum(age, 1)])


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    derive_annual = "annual_mileage" in numeric

    numeric_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=not derive_annual))]
    if derive_annual:
        numeric_steps.append(("derive_annual_mileage", FunctionTransformer(append_annual_mileage)))
    numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(
        numeric_steps
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)],
        remainder="drop",
    )


def make_estimator(numeric: list[str], categorical: list[str], target_scale: str, trees: int = 200):
    regressor = Pipeline(
        [
            ("preprocess", make_preprocessor(numeric, categorical)),
            ("model", RandomForestRegressor(n_estimators=trees, random_state=SEED, n_jobs=-1)),
        ]
    )
    if target_scale == "log1p":
        return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)
    if target_scale == "price":
        return regressor
    raise ValueError(target_scale)


def metric_row(name: str, model, x_train, y_train, x_test, y_test) -> dict:
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)
    return {
        "model": name,
        "train_r2": r2_score(y_train, train_pred),
        "test_r2": r2_score(y_test, test_pred),
        "mae_usd": mean_absolute_error(y_test, test_pred),
        "rmse_usd": mean_squared_error(y_test, test_pred) ** 0.5,
        "train_test_r2_gap": r2_score(y_train, train_pred) - r2_score(y_test, test_pred),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    governance, audit = write_governance_outputs(raw)
    data, numeric, categorical = make_model_data(governance)
    feature_cols = numeric + categorical
    x = data[feature_cols]
    y = data["price"].astype(float)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=SEED
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    # Compare the target scales using training folds and dollar-scale MAE.
    scale_rows = []
    for scale in ("price", "log1p"):
        estimator = make_estimator(numeric, categorical, scale)
        cv_result = cross_validate(
            estimator,
            x_train,
            y_train,
            cv=cv,
            scoring={"mae": "neg_mean_absolute_error", "r2": "r2"},
            n_jobs=1,
            return_train_score=False,
        )
        scale_rows.append(
            {
                "target_scale": scale,
                "cv_mae_usd_mean": -float(cv_result["test_mae"].mean()),
                "cv_mae_usd_std": float(cv_result["test_mae"].std()),
                "cv_r2_mean": float(cv_result["test_r2"].mean()),
            }
        )
    pd.DataFrame(scale_rows).to_csv(OUTPUT_DIR / "target_scale_cv.csv", index=False)
    selected_scale = min(scale_rows, key=lambda row: row["cv_mae_usd_mean"])["target_scale"]

    # Freeze the final training-CV grid confirmed in the Notebook.
    base = make_estimator(numeric, categorical, selected_scale, trees=100)
    nested = "regressor__model__" if selected_scale == "log1p" else "model__"
    param_grid = {
        nested + "n_estimators": [400, 500, 600],
        nested + "max_depth": [6, 8, 10],
        nested + "min_samples_split": [16, 32, 64, 128],
    }
    search = GridSearchCV(
        base,
        param_grid=param_grid,
        scoring="neg_mean_absolute_error",
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=True,
    )
    print("Final grid: 36 candidates x 5 folds = 180 CV fits", flush=True)
    search.fit(x_train, y_train)
    first_grid_cv_fits = len(search.cv_results_["params"]) * cv.get_n_splits()

    def on_boundary(result, grid):
        return any(
            value == values[0] or value == values[-1]
            for key, value in result.best_params_.items()
            for values in [grid[key]]
        )

    final_grid_cv_fits = len(search.cv_results_["params"]) * cv.get_n_splits()
    best = search.best_estimator_

    estimators = {"RandomForest": best}
    for name, algorithm in {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=SEED),
        "GradientBoosting": GradientBoostingRegressor(random_state=SEED),
        "KNNRegressor": KNeighborsRegressor(n_neighbors=5, n_jobs=-1),
    }.items():
        pipeline = Pipeline([("preprocess", make_preprocessor(numeric, categorical)), ("model", algorithm)])
        estimator = (TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)
                     if selected_scale == "log1p" else pipeline)
        estimator.fit(x_train, y_train)
        estimators[name] = estimator
    order = ["LinearRegression", "DecisionTree", "RandomForest", "GradientBoosting", "KNNRegressor"]
    metrics = [dict(metric_row(name, estimators[name], x_train, y_train, x_test, y_test),
                    target_scale=selected_scale) for name in order]
    pd.DataFrame(metrics).to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    ablation_rows = []
    for feature_set in ("core", "regional", "annual_mileage", "extended", "model", "size"):
        print("Training-only ablation:", feature_set, flush=True)
        ab_data, ab_numeric, ab_categorical = make_model_data(governance, feature_set)
        ab_features = ab_numeric + ab_categorical
        ab_x, ab_y = ab_data[ab_features], ab_data["price"].astype(float)
        ab_x_train, _, ab_y_train, _ = train_test_split(
            ab_x, ab_y, test_size=TEST_SIZE, random_state=SEED
        )
        ab_model = make_estimator(ab_numeric, ab_categorical, selected_scale, trees=300)
        ab_model.set_params(**search.best_params_)
        ab_result = cross_validate(
            ab_model, ab_x_train, ab_y_train, cv=cv,
            scoring="neg_mean_absolute_error", n_jobs=1,
        )
        ablation_rows.append({
            "feature_set": feature_set,
            "features": ",".join(ab_features),
            "cv_mae_usd_mean": -float(ab_result["test_score"].mean()),
            "cv_mae_usd_std": float(ab_result["test_score"].std()),
        })
    pd.DataFrame(ablation_rows).to_csv(OUTPUT_DIR / "feature_ablation_cv.csv", index=False)

    import joblib

    joblib.dump(best, OUTPUT_DIR / "rf_model.pkl")
    reloaded = joblib.load(OUTPUT_DIR / "rf_model.pkl")
    reload_error = float(np.max(np.abs(best.predict(x_test.head(10)) - reloaded.predict(x_test.head(10)))) )
    assert reload_error < 1e-8
    (OUTPUT_DIR / "model_persistence_verification.json").write_text(
        json.dumps({"max_prediction_error": reload_error, "passed": True}, indent=2), encoding="utf-8")
    pd.DataFrame(search.cv_results_).to_csv(OUTPUT_DIR / "grid_search_results.csv", index=False)
    selected = {
        "selected_target_scale": selected_scale,
        "best_params": search.best_params_,
        "best_cv_mae_usd": float(-search.best_score_),
        "cv_folds": 5,
        "final_grid_cv_fits": int(final_grid_cv_fits),
        "total_grid_cv_fits": int(first_grid_cv_fits),
        "best_params_on_grid_boundary": on_boundary(search, param_grid),
        "parameter_grid": param_grid,
        "test_set_role": "descriptive final evaluation; previously inspected during interactive development, not an untouched external validation set",
        "feature_columns": feature_cols,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
    }
    (OUTPUT_DIR / "model_selection.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Holdout diagnostics: descriptive only, never used to choose the model.
    pred = best.predict(x_test)
    residual = y_test.to_numpy() - pred
    holdout = pd.DataFrame({"actual_price": y_test.to_numpy(), "predicted_price": pred, "residual": residual})
    holdout["price_group"] = np.select(
        [holdout["actual_price"].eq(1500), holdout["actual_price"].gt(1500)],
        ["price=1500", "price>1500"],
        default="price<1500",
    )
    holdout.to_csv(OUTPUT_DIR / "holdout_predictions.csv", index=False)
    group_metrics = holdout.groupby("price_group").apply(
        lambda g: pd.Series({"n": len(g), "mae_usd": g.residual.abs().mean(), "rmse_usd": np.sqrt(np.mean(g.residual**2))}),
        include_groups=False,
    )
    group_metrics.to_csv(OUTPUT_DIR / "price_group_errors.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(pred, residual, alpha=0.45, s=14)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set(title="Holdout residuals", xlabel="Predicted price (USD)", ylabel="Residual (USD)")
    axes[1].hist(residual, bins=40, color="#4978a8", edgecolor="white")
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set(title="Residual distribution", xlabel="Residual (USD)", ylabel="Listings")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "residual_diagnostics.png", dpi=180)
    plt.close(fig)

    # Model-agnostic importance is in dollars and is available even without SHAP installed.
    pi = permutation_importance(
        best,
        x_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=SEED,
        n_jobs=1,
    )
    pd.DataFrame(
        {"feature": feature_cols, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std}
    ).sort_values("importance_mean", ascending=False).to_csv(
        OUTPUT_DIR / "permutation_importance_raw_features.csv", index=False
    )

    print("Rows:", audit["raw_rows"], "→", audit["deduplicated_rows"], "→", audit["model_rows"])
    print("Selected target scale:", selected_scale)
    print("Best parameters:", search.best_params_)
    print(pd.DataFrame(metrics).to_string(index=False))
    print("Grid CV fits:", selected["total_grid_cv_fits"], "Boundary optimum:", selected["best_params_on_grid_boundary"])


if __name__ == "__main__":
    main()
