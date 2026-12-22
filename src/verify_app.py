"""Functional checks against Streamlit widgets and saved model artifacts."""
import json

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.data_pipeline import OUTPUT_DIR, ROOT, CURRENT_YEAR


def main():
    report = {}
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()

    def healthy():
        assert not app.exception, str(app.exception)

    healthy()
    assert [metric.value for metric in app.metric][:2] == ["8,000", "7,988"]
    report["overview"] = True

    app.sidebar.radio[0].set_value("车源搜索").run()
    healthy()
    app.selectbox[0].set_value("boston")
    app.selectbox[1].set_value("toyota")
    app.slider[0].set_value(10000).run()
    healthy()
    rows = app.dataframe[0].value
    assert len(rows) and rows.region.eq("boston").all()
    assert rows.manufacturer.eq("toyota").all() and rows.price.le(10000).all()
    report["combined_search_filters"] = True
    app.slider[0].set_value(1).run()
    healthy()
    assert app.dataframe[0].value.price.le(1).all()
    report["empty_or_low_price_search"] = True

    app.sidebar.radio[0].set_value("智能估价").run()
    healthy()
    app.number_input[0].set_value(2021)
    app.number_input[1].set_value(51970)
    for widget, value in [("品牌", "hyundai"), ("车况", "good"), ("燃料", "gas"), ("变速箱", "automatic")]:
        next(w for w in app.selectbox if w.label == widget).set_value(value)
    next(w for w in app.button if w.label == "估价").click().run()
    healthy()
    x = pd.DataFrame([dict(car_age=CURRENT_YEAR-2021, odometer=51970,
                           manufacturer="hyundai", condition="good", fuel="gas", transmission="automatic")])
    metadata = json.loads((OUTPUT_DIR / "model_selection.json").read_text(encoding="utf-8"))
    expected = joblib.load(OUTPUT_DIR / "rf_model.pkl").predict(x.reindex(columns=metadata["feature_columns"]))[0]
    assert app.metric[0].value == f"${expected:,.0f}"
    report["estimate_matches_saved_model"] = True

    bundle = joblib.load(OUTPUT_DIR / "recommendation_model.pkl")
    app.sidebar.radio[0].set_value("相似车推荐").run()
    healthy()
    query = "5057414495"
    app.selectbox[0].set_value(query)
    next(w for w in app.button if w.label == "查找 Top-5").click().run()
    healthy()
    rows = app.dataframe[0].value
    assert len(rows) == 5 and rows.id.is_unique and not rows.id.eq(int(query)).any()
    cars = bundle["cars"]
    q = cars.loc[cars.id.eq(int(query)), bundle["feature_columns"]]
    encoded = bundle["preprocessor"].transform(q)
    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()
    distances, positions = bundle["neighbors"].kneighbors(bundle["scaler"].transform(encoded))
    picks = [(d, i) for d, i in zip(distances[0], positions[0]) if cars.iloc[i].id != int(query)][:5]
    report["recommendation_five_unique_excluding_query"] = True
    report["recommendation_matches_notebook_ids"] = rows.id.tolist() == cars.iloc[[i for _, i in picks]].id.tolist()
    report["recommendation_matches_notebook_distances"] = bool(np.allclose(rows.distance, [d for d, _ in picks]))
    (OUTPUT_DIR / "app_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
