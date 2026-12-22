from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_pipeline import OUTPUT_DIR, load_raw, build_governance_table


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    data, _ = build_governance_table(raw)
    core = data.loc[data["include_in_model"]].copy()
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(core["price"], bins=50, color="#4978a8", edgecolor="white")
    ax.set(title="Listing price distribution (modeling population)", xlabel="Price (USD)", ylabel="Listings")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "fig01_price_distribution.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(np.log1p(core.price), bins=45, color="#d07b39", edgecolor="white")
    ax.set(title="log1p price distribution", xlabel="log1p(price in USD)", ylabel="Listings")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "fig02_log_price_distribution.png", dpi=180); plt.close(fig)

    core["car_age"] = 2024 - core.year
    fig, ax = plt.subplots(figsize=(8, 5))
    levels = sorted(core.condition.dropna().unique())
    ax.boxplot([core.loc[core.condition.eq(level), "price"] for level in levels], showfliers=False)
    ax.set_xticks(range(1, len(levels) + 1), levels, rotation=25)
    ax.set(title="Price by reported condition", xlabel="Condition", ylabel="Price (USD)")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "fig03_price_by_condition.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sample = core.sample(min(2000, len(core)), random_state=42)
    ax.scatter(sample.car_age, sample.price, alpha=.35, s=20)
    ax.set(title="Listing price by vehicle age", xlabel="Vehicle age (years, reference 2024)", ylabel="Price (USD)")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "fig04_price_by_age.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(sample.odometer, sample.price, alpha=.35, s=20)
    ax.set(title="Listing price by odometer", xlabel="Odometer (miles)", ylabel="Price (USD)")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "fig05_price_by_odometer.png", dpi=180); plt.close(fig)

    top_regions = core.region.value_counts().head(10).index
    region_data = core[core.region.isin(top_regions)]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([region_data.loc[region_data.region.eq(level), "price"] for level in top_regions], showfliers=False)
    ax.set_xticks(range(1, len(top_regions) + 1), top_regions, rotation=30)
    ax.set(title="Price by region (top 10 by listing count)", xlabel="Region", ylabel="Price (USD)")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "fig06_price_by_region.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    counts = data["price"].value_counts().head(12).sort_values()
    counts.plot.barh(ax=ax, color="#4978a8")
    ax.set(title="Most frequent listed prices", xlabel="Listings", ylabel="Price (USD)")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "fig07_price_concentration.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    corr = core[["price", "car_age", "odometer"]].corr()
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=25)
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    ax.set(title="Numeric feature correlation")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "fig08_numeric_correlation.png", dpi=180); plt.close(fig)

    print("Created 8 figures in", OUTPUT_DIR)


if __name__ == "__main__":
    main()
