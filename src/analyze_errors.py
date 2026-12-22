"""Reproduce the Notebook's price-segment and missing-input diagnostics."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_pipeline import OUTPUT_DIR, build_governance_table, load_raw, make_model_data


def main():
    data, numeric, categorical = make_model_data(build_governance_table(load_raw())[0])
    _, x, _, y = train_test_split(data[numeric + categorical], data.price, test_size=.2, random_state=42)
    model = joblib.load(OUTPUT_DIR / "rf_model.pkl")
    errors = x.copy()
    errors.insert(0, "id", data.loc[x.index, "id"])
    errors["actual_price_usd"] = y
    errors["predicted_price_usd"] = model.predict(x)
    errors["residual_usd"] = y - errors.predicted_price_usd
    errors["absolute_error_usd"] = errors.residual_usd.abs()
    errors["price_group"] = np.select([y.lt(1500), y.eq(1500), y.le(10000), y.le(20000)],
        ["Below 1500", "Exactly 1500", "1500–10000", "10000–20000"], default="Above 20000")
    age, odo = x.car_age.isna(), x.odometer.isna()
    errors["key_feature_missing_group"] = np.select([age & odo, age & ~odo, ~age & odo],
        ["Both missing", "Age missing only", "Odometer missing only"], default="Both observed")
    errors.to_csv(OUTPUT_DIR / "test_vehicle_errors.csv", index_label="source_row_index")
    errors.nlargest(10, "absolute_error_usd").to_csv(OUTPUT_DIR / "worst_vehicle_errors.csv", index_label="source_row_index")
    def stats(g):
        return pd.Series({"sample_count": len(g), "sample_share_pct": len(g)/len(errors)*100,
            "mean_actual_price_usd": g.actual_price_usd.mean(), "mae_usd": g.absolute_error_usd.mean(),
            "rmse_usd": np.sqrt(np.mean(g.residual_usd**2)), "mean_residual_usd": g.residual_usd.mean(),
            "p90_absolute_error_usd": g.absolute_error_usd.quantile(.9)})
    for field, file, figure in [("price_group", "price_segment_errors", "price_segment_mae"),
                               ("key_feature_missing_group", "missing_feature_errors", "missing_feature_mae")]:
        table = errors.groupby(field, sort=False).apply(stats, include_groups=False).reset_index()
        if field == "key_feature_missing_group": table = table.rename(columns={field:"missing_group"})
        table.to_csv(OUTPUT_DIR / f"{file}.csv", index=False)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(table.iloc[:,0], table.mae_usd, color="#4978a8")
        ax.set(title="Test MAE by " + field.replace("_", " "), ylabel="MAE (USD)")
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"{figure}.png", dpi=180); plt.close(fig)
    within = errors.groupby(["price_group", "key_feature_missing_group"], observed=True).apply(stats, include_groups=False).reset_index()
    within["small_sample"] = within.sample_count < 30
    within.to_csv(OUTPUT_DIR / "missing_errors_within_price_segments.csv", index=False)
    pd.crosstab(errors.key_feature_missing_group, errors.price_group, normalize="index").mul(100).to_csv(
        OUTPUT_DIR / "missing_group_price_composition.csv")
    metrics = pd.read_csv(OUTPUT_DIR / "model_metrics.csv").set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    metrics[["train_r2", "test_r2"]].plot.bar(ax=axes[0], color=["#9bb9d5", "#4978a8"])
    metrics[["mae_usd", "rmse_usd"]].plot.bar(ax=axes[1], color=["#4978a8", "#d07b39"])
    axes[0].set(title="Training and test R²", ylabel="R²")
    axes[1].set(title="Test prediction errors", ylabel="Error (USD)")
    for ax in axes: ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "five_model_comparison.png", dpi=180); plt.close(fig)
    print("Reproduced price, missing-input and five-model diagnostics", flush=True)


if __name__ == "__main__":
    main()
