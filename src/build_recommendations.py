"""Persist the exact recommendation preprocessing used in the Notebook and app."""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.data_pipeline import OUTPUT_DIR, build_governance_table, load_raw, make_model_data


def main():
    data, numeric, categorical = make_model_data(build_governance_table(load_raw())[0])
    features = numeric + categorical
    x_train, _ = train_test_split(data[features], test_size=.2, random_state=42)
    model = joblib.load(OUTPUT_DIR / "rf_model.pkl")
    pipeline = model.regressor_ if hasattr(model, "regressor_") else model
    prep = pipeline.named_steps["preprocess"]
    def dense(values):
        return values.toarray() if hasattr(values, "toarray") else values
    scaler = StandardScaler().fit(dense(prep.transform(x_train)))
    matrix = scaler.transform(dense(prep.transform(data[features])))
    neighbors = NearestNeighbors(n_neighbors=6, metric="euclidean").fit(matrix)
    cars = data.reset_index(drop=True)
    assert cars.id.is_unique
    bundle = dict(feature_columns=features, preprocessor=prep, scaler=scaler, neighbors=neighbors, cars=cars)
    joblib.dump(bundle, OUTPUT_DIR / "recommendation_model.pkl")
    loaded = joblib.load(OUTPUT_DIR / "recommendation_model.pkl")
    query_id = 5057414495
    position = int(cars.index[cars.id.eq(query_id)][0])
    distances, positions = neighbors.kneighbors(matrix[[position]])
    picks = [(d, i) for d,i in zip(distances[0], positions[0]) if cars.iloc[i].id != query_id][:5]
    query_input = cars.iloc[[position]][features]
    after_distances, after_positions = loaded["neighbors"].kneighbors(
        loaded["scaler"].transform(dense(loaded["preprocessor"].transform(query_input))))
    assert np.array_equal(positions, after_positions)
    error = float(np.max(np.abs(distances-after_distances)))
    assert error < 1e-8
    recs = cars.iloc[[i for _,i in picks]][["id","manufacturer","model","condition","car_age","odometer","price"]].copy()
    recs["distance"] = [d for d,_ in picks]
    recs["similarity_score"] = 1/(1+recs.distance)
    query = cars.iloc[position]
    for field, name in [("price","price_difference_usd"),("car_age","age_difference_years"),("odometer","odometer_difference_miles")]:
        recs[name] = recs[field] - query[field]
    assert len(recs)==5 and not recs.id.eq(query_id).any()
    recs.to_csv(OUTPUT_DIR / "recommendation_example.csv", index=False)
    (OUTPUT_DIR / "recommendation_verification.json").write_text(json.dumps(dict(
        query_id=query_id, top5_ids_match=True, max_distance_error=error, query_vehicle_excluded=True,
        recommended_ids=recs.id.astype(int).tolist()), indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9,5))
    ax.bar(["Query"]+[f"Top {i}" for i in range(1,6)], [query.price]+recs.price.tolist(),
           color=["#d07b39"]+["#4978a8"]*5)
    ax.set(title="Query and Top-5 listing price comparison", ylabel="Listing price (USD)")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "recommendation_price_comparison.png", dpi=180); plt.close(fig)
    print("Saved and verified recommendation bundle", flush=True)


if __name__ == "__main__":
    main()
