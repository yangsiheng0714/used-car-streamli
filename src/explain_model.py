from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.data_pipeline import OUTPUT_DIR, load_raw, build_governance_table, make_model_data


def main() -> None:
    try:
        import shap
    except ImportError as exc:
        raise SystemExit("SHAP is not installed. Install project requirements, then rerun this command.") from exc

    model = joblib.load(OUTPUT_DIR / "rf_model.pkl")
    selection = json.loads((OUTPUT_DIR / "model_selection.json").read_text(encoding="utf-8"))
    governance, _ = build_governance_table(load_raw())
    data, numeric, categorical = make_model_data(governance)
    features = numeric + categorical
    x = data[features]
    _, x_test, _, y_test = __import__("sklearn.model_selection", fromlist=["train_test_split"]).train_test_split(
        x, data.price, test_size=0.2, random_state=42
    )

    # SHAP explains the forest's model output; for log1p target this is log-price scale.
    estimator = model.regressor_ if hasattr(model, "regressor_") else model
    prep = estimator.named_steps["preprocess"]
    forest = estimator.named_steps["model"]
    sample = x_test.sample(min(100, len(x_test)), random_state=42)
    transformed = prep.transform(sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    names = prep.get_feature_names_out()
    transformed_df = pd.DataFrame(transformed, columns=names, index=sample.index)

    transformed = np.asarray(transformed, dtype=np.float64)
    explainer = shap.TreeExplainer(forest, feature_perturbation="tree_path_dependent", model_output="raw")
    values = explainer(transformed)
    shap.summary_plot(values, transformed_df, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_global_bar.png", dpi=180, bbox_inches="tight")
    plt.close()
    shap.summary_plot(values, transformed_df, show=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_global_summary.png", dpi=180, bbox_inches="tight")
    plt.close()
    single = shap.Explanation(values=values.values[0], base_values=float(values.base_values[0]), feature_names=list(names))
    shap.plots.waterfall(single, show=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_single_vehicle.png", dpi=180, bbox_inches="tight")
    plt.close()

    shap.save_html(str(OUTPUT_DIR / "shap_single_force.html"), shap.force_plot(
        float(values.base_values[0]), values.values[0], feature_names=list(names)))
    additivity = float(np.max(np.abs(values.base_values + values.values.sum(axis=1) - forest.predict(transformed))))
    assert additivity < 1e-6
    pd.DataFrame({"feature": names, "mean_abs_shap_usd": np.abs(values.values).mean(axis=0)}).sort_values(
        "mean_abs_shap_usd", ascending=False).to_csv(OUTPUT_DIR / "shap_encoded_importance.csv", index=False)
    contributions = pd.DataFrame({"feature": names, "shap_contribution_usd": values.values[0]})
    contributions["absolute_contribution"] = contributions.shap_contribution_usd.abs()
    contributions.sort_values("absolute_contribution", ascending=False).to_csv(
        OUTPUT_DIR / "shap_single_vehicle_contributions.csv", index=False)
    grouped = {}
    for field in features:
        mask = [name in {f"numeric__{field}", f"numeric__missingindicator_{field}"} if field in numeric
                else name.startswith(f"categorical__{field}_") for name in names]
        grouped[field] = values.values[:, mask].sum(axis=1)
    pi = permutation_importance(model, sample, y_test.loc[sample.index], scoring="neg_mean_absolute_error",
                                n_repeats=10, random_state=42, n_jobs=1)
    comparison = pd.DataFrame({"feature": features,
        "grouped_mean_abs_shap_usd": pd.DataFrame(grouped).abs().mean().reindex(features).to_numpy(),
        "permutation_mae_increase_usd": pi.importances_mean, "permutation_std_usd": pi.importances_std})
    comparison["shap_rank"] = comparison.grouped_mean_abs_shap_usd.rank(ascending=False, method="min").astype(int)
    comparison["permutation_rank"] = comparison.permutation_mae_increase_usd.rank(ascending=False, method="min").astype(int)
    comparison = comparison.sort_values("shap_rank")
    comparison.to_csv(OUTPUT_DIR / "shap_permutation_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ordered = comparison.iloc[::-1]
    axes[0].barh(ordered.feature, ordered.grouped_mean_abs_shap_usd, color="#4978a8")
    axes[0].set(title="Grouped SHAP importance", xlabel="Mean absolute contribution (USD)")
    axes[1].barh(ordered.feature, ordered.permutation_mae_increase_usd, xerr=ordered.permutation_std_usd, color="#d07b39")
    axes[1].set(title="Permutation importance: 10 repeats", xlabel="Increase in MAE (USD)")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "shap_permutation_comparison.png", dpi=180); plt.close(fig)
    (OUTPUT_DIR / "shap_metadata.json").write_text(
        json.dumps(
            {
                "target_scale": selection["selected_target_scale"],
                "explanation_output_scale": "log-price" if selection["selected_target_scale"] == "log1p" else "USD",
                "sample_size": len(sample),
                "max_additivity_error": additivity,
                "feature_names": list(names),
                "sample_indices": sample.index.tolist(),
                "query_vehicle_id": int(data.loc[sample.index[0], "id"]),
                "base_value": float(values.base_values[0]),
                "first_prediction_model_scale": float(forest.predict(transformed[:1])[0]),
                "passed": True,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("SHAP outputs created; max additivity error:", additivity)


if __name__ == "__main__":
    main()
