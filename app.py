from __future__ import annotations

import html
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

from src.data_pipeline import CURRENT_YEAR, OUTPUT_DIR, build_governance_table, load_raw


st.set_page_config(page_title="AutoScope · 二手车数据实验室", page_icon="🚘", layout="wide")
st.markdown("""<style>
.stApp{background:#f4f7fa;color:#172b3a}.block-container{max-width:1450px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#122935}[data-testid="stSidebar"] *{color:#e2edf0}
[data-testid="stSidebar"] [role="radiogroup"]{gap:12px}h1,h2,h3{letter-spacing:-.025em}
h1{font-size:2rem!important}h3{font-size:1.15rem!important}
[data-testid="stMetric"]{background:white;border:1px solid #e4ebef;border-radius:16px;padding:20px;box-shadow:0 4px 18px #12293504}
[data-testid="stMetricLabel"]{color:#758491}[data-testid="stMetricValue"]{font-weight:700;color:#143e48}
[data-testid="stForm"]{background:white;border-radius:18px;border:1px solid #e2e9ee;padding:24px}
.hero{background:linear-gradient(115deg,#123441,#0b6d68);border-radius:22px;padding:34px 38px;margin-bottom:26px;color:white;position:relative;overflow:hidden}
.hero:after{content:'';position:absolute;width:270px;height:270px;border:45px solid #ffffff08;border-radius:50%;right:-30px;top:-95px;pointer-events:none}
.hero .eyebrow{font-size:11px;letter-spacing:3px;color:#a6dad5;font-weight:700}
.hero h1{color:white!important;margin:12px 0 4px;font-size:2.1rem!important}.hero p{color:#c6e0e0;margin:0;max-width:780px;font-size:14px;line-height:1.9}
.car-card{background:white;border:1px solid #e2e9ee;border-radius:16px;padding:20px;margin-bottom:14px;min-height:180px}
.car-card .brand{font-size:11px;letter-spacing:1.5px;color:#7a8b97;text-transform:uppercase}.car-card h3{margin:8px 0;color:#173b48}
.car-card .price{font-size:27px;font-weight:750;color:#087f77;margin:12px 0}.car-card .spec{font-size:13px;color:#71838f;line-height:1.9}
.car-card .meta{border-top:1px solid #edf1f4;margin-top:14px;padding-top:12px;font-size:11px;color:#85949e}
.note{background:#e8f2f3;border-left:3px solid #16877e;border-radius:0 10px 10px 0;padding:16px 20px;color:#476974;font-size:13px;line-height:1.8;margin:14px 0 22px}
.result-panel{border-radius:18px;background:linear-gradient(145deg,#173e4a,#086e66);color:white;padding:28px;margin:12px 0}
.result-panel .amount{font-size:42px;font-weight:750;letter-spacing:-2px;margin:10px 0}.result-panel p{color:#bfdfdb;font-size:13px}
.section-kicker{color:#087f77;font-size:11px;font-weight:700;letter-spacing:2px;margin-top:22px}
.footer{margin-top:40px;padding-top:20px;border-top:1px solid #dfe7ed;color:#81919c;font-size:11px;line-height:1.9}button{border-radius:10px!important}
@media(max-width:700px){.hero{padding:24px}.hero h1{font-size:1.65rem!important}.block-container{padding-top:4rem}}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    return build_governance_table(load_raw())[0]


@st.cache_resource
def load_model():
    return joblib.load(OUTPUT_DIR / "rf_model.pkl")


@st.cache_resource
def build_recommender():
    bundle = joblib.load(OUTPUT_DIR / "recommendation_model.pkl")
    prep = Pipeline([("preprocessor", bundle["preprocessor"]), ("scaler", bundle["scaler"])])
    numeric = ["car_age", "odometer"]
    categorical = [c for c in bundle["feature_columns"] if c not in numeric]
    return bundle["cars"].reset_index(drop=True), prep, bundle["neighbors"], numeric, categorical


def safe(value):
    return "未提供" if pd.isna(value) else html.escape(str(value))


def number(value, suffix=""):
    return "未提供" if pd.isna(value) else f"{value:,.0f}{suffix}"


def hero(kicker, title, description):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{description}</p></div>', unsafe_allow_html=True)


def car_card(car, rank=None):
    heading = f"{rank:02d} / " if rank is not None else ""
    year_label = "年份未提供" if pd.isna(car.year) else str(int(car.year))
    st.markdown(f'''<div class="car-card"><div class="brand">{heading}{safe(car.manufacturer)} · {safe(car.get('region', ''))}</div>
    <h3>{safe(car.manufacturer).title()} / {year_label}</h3>
    <div class="price">${car.price:,.0f}</div><div class="spec">{number(car.car_age, ' 年车龄')} · {number(car.odometer, ' mi')}<br>车况：{safe(car.condition)}</div>
    <div class="meta">挂牌 #{int(car.id)} · 教学样本</div></div>''', unsafe_allow_html=True)


def chart(frame, x, y, color="#138b80"):
    st.vega_lite_chart(frame, {
        "mark": {"type": "bar", "color": color, "tooltip": True},
        "encoding": {"x": {"field": x, "type": "nominal", "sort": None, "axis": {"labelAngle": -25}}, "y": {"field": y, "type": "quantitative"}},
        "height": 265,
        "config": {"view": {"stroke": None}, "axis": {"gridColor": "#e8eef2", "labelColor": "#71838f"}},
    }, width="stretch")


df = load_data()
valid = df.loc[df.include_in_model]
with st.sidebar:
    st.markdown("### ◈ AutoScope")
    st.divider()
    page = st.radio("功能页面", ["首页总览", "车源搜索", "车辆详情", "智能估价", "相似车推荐"])

if page == "首页总览":
    hero("AUTOSCOPE / MARKET OVERVIEW", "看见数据，理解车价。", "从 8,150 条原始挂牌出发，连接数据治理、可解释估价与相似车推荐，探索教学样本中的价格规律。")
    a, b, c, d = st.columns(4)
    a.metric("去重挂牌数", f"{len(df):,}")
    b.metric("纳入建模", f"{len(valid):,}")
    c.metric("挂牌中位价", f"${valid.price.median():,.0f}")
    d.metric("覆盖地区", str(df.region.nunique()))
    st.subheader("挂牌市场画像")
    left, right = st.columns([1.25, 1])
    with left, st.container(border=True):
        st.markdown("**价格区间分布**")
        bands = pd.cut(valid.price, [0, 1500, 5000, 10000, 15000, 20000, np.inf], labels=["≤1,500", "1,500–5,000", "5,000–10,000", "10,000–15,000", "15,000–20,000", ">20,000"])
        chart(bands.value_counts(sort=False).rename_axis("价格区间（美元）").reset_index(name="挂牌数量"), "价格区间（美元）", "挂牌数量")
    with right, st.container(border=True):
        st.markdown("**地区车源规模**")
        chart(valid.region.value_counts().rename_axis("地区").reset_index(name="挂牌数量"), "地区", "挂牌数量", "#597d9d")
    st.markdown('<div class="note">数据边界：品牌与车型为随机配对，价格存在集中取值；此处展示样本特征，不代表真实市场成交规律。</div>', unsafe_allow_html=True)
    st.subheader("模型表现，有据可查")
    if (OUTPUT_DIR / "model_metrics.csv").exists():
        metrics = pd.read_csv(OUTPUT_DIR / "model_metrics.csv")
        rf = metrics.loc[metrics.model.str.startswith("RandomForest")].iloc[0]
        a, b, c = st.columns(3)
        a.metric("随机森林 · 测试 R²", f"{rf.test_r2:.4f}")
        b.metric("平均绝对误差 · MAE", f"${rf.mae_usd:,.0f}")
        c.metric("均方根误差 · RMSE", f"${rf.rmse_usd:,.0f}")
        tabs = st.tabs(["模型对比", "归因解释", "数据分析图集"])
        with tabs[0]:
            st.dataframe(metrics, hide_index=True, width="stretch")
            st.caption("随机森林经过参数搜索，其余模型为固定参数对照。全部采用相同划分与美元指标口径。")
        with tabs[1]:
            for name in ["shap_global_bar.png", "shap_single_vehicle.png"]:
                if (OUTPUT_DIR / name).exists(): st.image(str(OUTPUT_DIR / name), width="stretch")
            st.caption("SHAP 展示模型贡献，不代表因果关系。")
        with tabs[2]:
            figures = sorted(OUTPUT_DIR.glob("fig*.png"))
            if figures:
                selected = st.selectbox("选择分析图", figures, format_func=lambda p: p.stem)
                st.image(str(selected), width="stretch")

elif page == "车源搜索":
    hero("INVENTORY / DISCOVER", "找到值得进一步了解的挂牌。", "组合地区、品牌与预算筛选，浏览车辆属性。异常挂牌保留标记，方便对照治理结果。")
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1, 1.6])
        region = c1.selectbox("地区", ["全部"] + sorted(df.region.dropna().unique().tolist()))
        brand = c2.selectbox("品牌", ["全部"] + sorted(df.manufacturer.dropna().unique().tolist()))
        max_price = c3.slider("最高价格（美元）", int(df.price.min()), int(df.price.max()), int(valid.price.quantile(.75)))
    result = df[df.price.le(max_price)]
    if region != "全部": result = result[result.region.eq(region)]
    if brand != "全部": result = result[result.manufacturer.eq(brand)]
    st.subheader(f"筛选结果 · {len(result):,} 条")
    st.caption("卡片展示当前结果前 6 条，完整结果可以下载。")
    if result.empty: st.info("当前条件下没有挂牌，试试放宽预算或选择其他地区。")
    columns = st.columns(3)
    for i, (_, car) in enumerate(result.head(6).iterrows()):
        with columns[i % 3]:
            car_card(car)
            if car.price_business_flag: st.warning("异常价格标记 · 不参与建模")
    st.dataframe(result[["id", "region", "price", "year", "manufacturer", "model", "condition", "odometer", "price_business_flag"]].head(300), hide_index=True, width="stretch")
    st.download_button("下载筛选结果 CSV", result.to_csv(index=False).encode("utf-8-sig"), "filtered_cars.csv", "text/csv")

elif page == "车辆详情":
    hero("VEHICLE / PROFILE", "一辆车的完整数据档案。", "查看挂牌属性、缺失信息和治理标记，将感兴趣的挂牌加入收藏。")
    car_id = st.selectbox("挂牌编号", df.id.astype(str).tolist())
    car = df.loc[df.id.astype(str).eq(car_id)].iloc[0]
    left, right = st.columns([1, 2])
    with left:
        car_card(car)
        if st.button("收藏此挂牌", type="primary", width="stretch"):
            with sqlite3.connect(OUTPUT_DIR / "cars.db") as conn:
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("INSERT INTO favorites(car_id) VALUES (?)", (int(car_id),))
            st.success("已收藏")
        if st.button("记录浏览", width="stretch"):
            with sqlite3.connect(OUTPUT_DIR / "cars.db") as conn:
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("INSERT INTO browsing_history(car_id) VALUES (?)", (int(car_id),))
            st.success("已写入浏览记录")
    with right, st.container(border=True):
        st.subheader("车辆属性")
        labels = {"manufacturer": "品牌", "region": "地区", "year": "车辆年份", "car_age": "车龄（年）", "odometer": "里程（英里）", "condition": "车况", "fuel": "燃料", "transmission": "变速箱", "drive": "驱动方式", "size": "车身尺寸"}
        for offset in range(0, len(labels), 2):
            for column, (key, label) in zip(st.columns(2), list(labels.items())[offset:offset+2]):
                column.markdown(f"**{label}**")
                column.write("未提供" if pd.isna(car[key]) else str(car[key]))
        st.divider()
        if car.include_in_model: st.success("纳入建模样本")
        else: st.warning("异常价格挂牌，仅保留用于治理展示")
        if pd.isna(car.car_age) or pd.isna(car.odometer): st.warning("车龄或里程信息缺失，相关估价需谨慎解读。")
    with st.expander("查看原始字段与治理标记"):
        st.dataframe(car.to_frame("值").astype(str), width="stretch")
    st.caption("车型字段与品牌为教学化随机配对，不用于判断车辆真实型号。")

elif page == "智能估价":
    hero("VALUATION / PRICE INTELLIGENCE", "让每一次估价，都有数据依据。", "输入车辆信息，使用已经训练并保存的随机森林模型估算挂牌价格。所有价格以美元计。")
    if not (OUTPUT_DIR / "rf_model.pkl").exists(): st.warning("请先运行模型训练流程。")
    else:
        model = load_model()
        left, right = st.columns([1.4, 1])
        with left, st.form("estimate"):
            st.subheader("填写车辆信息")
            col1, col2 = st.columns(2)
            year = col1.number_input("车辆年份", min_value=1990, max_value=CURRENT_YEAR, value=2018)
            odo = col1.number_input("里程（英里）", min_value=0, max_value=1_000_000, value=80_000)
            maker = col2.selectbox("品牌", sorted(df.manufacturer.dropna().unique()))
            condition = col2.selectbox("车况", sorted(df.condition.dropna().unique()))
            fuel = col1.selectbox("燃料", sorted(df.fuel.dropna().unique()))
            transmission = col2.selectbox("变速箱", sorted(df.transmission.dropna().unique()))
            submitted = st.form_submit_button("估价", type="primary", width="stretch")
        with right:
            if submitted:
                row = pd.DataFrame([{"car_age": CURRENT_YEAR-year, "odometer": odo, "manufacturer": maker, "condition": condition, "fuel": fuel, "transmission": transmission}])
                features = json.loads((OUTPUT_DIR / "model_selection.json").read_text(encoding="utf-8"))["feature_columns"]
                estimate = float(model.predict(row.reindex(columns=features))[0])
                st.metric("模型估价（美元）", f"${estimate:,.0f}")
                st.markdown(f'<div class="result-panel">ESTIMATED LISTING PRICE<div class="amount">${estimate:,.0f}</div><p>{safe(maker).title()} · {CURRENT_YEAR-year} 年车龄 · {odo:,} mi</p></div>', unsafe_allow_html=True)
                st.caption("教学样本挂牌价格估计，不代表真实成交价；此处未提供经过校准的置信区间。")
            else: st.markdown('<div class="result-panel">READY WHEN YOU ARE<div class="amount">准备估价</div><p>填写左侧车辆信息并提交，在这里查看模型估算结果。</p></div>', unsafe_allow_html=True)
            st.markdown("**使用提示**")
            st.write("年份和里程是当前模型的重要输入。请核对单位，避免将公里直接作为英里填入。")
            st.caption(f"车龄参考年为 {CURRENT_YEAR} 年，与课程数据一致。超出样本范围的车辆需人工核查。")

elif page == "相似车推荐":
    hero("SIMILARITY / FIND ALTERNATIVES", "从一辆车，发现更多可比较的选择。", "基于车辆属性检索 Top-5 相似挂牌，结合距离、车龄、里程和价格差异辅助比较。")
    data, prep, nn, numeric, categorical = build_recommender()
    query_id = st.selectbox("选择查询挂牌", data.id.astype(str).tolist())
    query = data.loc[data.id.astype(str).eq(query_id)].iloc[0]
    a, b, c = st.columns(3)
    a.metric("查询挂牌价格", f"${query.price:,.0f}")
    b.metric("车龄", number(query.car_age, " 年"))
    c.metric("里程", number(query.odometer, " mi"))
    if st.button("查找 Top-5", type="primary"):
        position = int(data.index[data.id.astype(str).eq(query_id)][0])
        distances, indices = nn.kneighbors(prep.transform(data[numeric + categorical].iloc[[position]]), n_neighbors=6)
        picks = [(distance, index) for distance, index in zip(distances[0], indices[0]) if data.iloc[index].id != query.id][:5]
        recs = data.iloc[[index for _, index in picks]].copy()
        recs["distance"] = [distance for distance, _ in picks]
        recs["similarity_score"] = 1 / (1 + recs.distance)
        recs["price_difference_usd"] = recs.price - query.price
        recs["age_difference_years"] = recs.car_age - query.car_age
        recs["odometer_difference_miles"] = recs.odometer - query.odometer
        st.subheader("你的相似挂牌")
        columns = st.columns(3)
        for rank, (_, car) in enumerate(recs.iterrows(), 1):
            with columns[(rank - 1) % 3]:
                car_card(car, rank)
                st.caption(f"距离 {car.distance:.3f} · 价格差 ${car.price_difference_usd:+,.0f}")
        st.dataframe(recs[["id", "price", "year", "car_age", "manufacturer", "condition", "odometer", "distance", "similarity_score", "price_difference_usd", "age_difference_years", "odometer_difference_miles"]], hide_index=True, width="stretch")
        st.caption("相似度为 1/(1+距离)，并非概率。价格不参与距离计算；缺失属性由训练期预处理器填补，不能视为真实属性相同。")
        st.download_button("下载本次推荐", recs.to_csv(index=False).encode("utf-8-sig"), "similar_cars.csv", "text/csv")

st.markdown('<div class="footer">AUTOSCOPE · PYTHON DATA ANALYSIS COURSE PROJECT<br>数据仅供学习演示 · 教学化 Craigslist 挂牌样本 · 模型归因不等于因果 · 美元 / 英里</div>', unsafe_allow_html=True)
