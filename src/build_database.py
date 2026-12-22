from __future__ import annotations

import sqlite3
import time

import pandas as pd

from src.data_pipeline import OUTPUT_DIR, load_raw, write_governance_outputs


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    governance, _ = write_governance_outputs(load_raw())
    db_path = OUTPUT_DIR / "cars.db"
    text_fields = ["region", "manufacturer", "model", "condition", "fuel", "transmission", "drive"]
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")

        def quote_name(name):
            return '"' + name.replace('"', '""') + '"'

        # 明确声明主键；重复初始化时保留表结构和用户记录
        definitions = []
        for column, dtype in governance.dtypes.items():
            if column == "id":
                definitions.append('"id" INTEGER PRIMARY KEY')
            else:
                sql_type = (
                    "INTEGER" if pd.api.types.is_bool_dtype(dtype)
                    or pd.api.types.is_integer_dtype(dtype)
                    else "REAL" if pd.api.types.is_float_dtype(dtype)
                    else "TEXT"
                )
                definitions.append(f"{quote_name(column)} {sql_type}")

        conn.execute(
            "CREATE TABLE IF NOT EXISTS cars ("
            + ", ".join(definitions) + ")"
        )

        id_info = next(
            row for row in conn.execute("PRAGMA table_info(cars)")
            if row[1] == "id"
        )
        if id_info[5] != 1:
            raise RuntimeError("cars.id 尚未声明为主键，请先迁移数据库。")

        columns = list(governance.columns)
        column_sql = ", ".join(map(quote_name, columns))
        placeholders = ", ".join("?" for _ in columns)
        updates = ", ".join(
            f"{quote_name(column)} = excluded.{quote_name(column)}"
            for column in columns if column != "id"
        )

        # 更新车辆而不是删表，保留收藏与浏览记录的关联
        records = (
            governance.astype(object)
            .where(governance.notna(), None)
            .itertuples(index=False, name=None)
        )
        conn.executemany(
            f"INSERT INTO cars ({column_sql}) VALUES ({placeholders}) "
            f"ON CONFLICT(id) DO UPDATE SET {updates}",
            records,
        )

        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_cars_id_unique ON cars(id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_cars_price ON cars(price)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_cars_region ON cars(region)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_cars_manufacturer ON cars(manufacturer)")
        conn.execute("CREATE TABLE IF NOT EXISTS favorites (id INTEGER PRIMARY KEY AUTOINCREMENT, car_id INTEGER NOT NULL REFERENCES cars(id), created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        conn.execute("CREATE TABLE IF NOT EXISTS browsing_history (id INTEGER PRIMARY KEY AUTOINCREMENT, car_id INTEGER NOT NULL REFERENCES cars(id), viewed_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        conn.execute("DROP TABLE IF EXISTS cars_fts")
        cols = ", ".join(f'"{c}"' for c in text_fields)
        conn.execute(f"CREATE VIRTUAL TABLE cars_fts USING fts5({cols})")
        conn.execute(f"INSERT INTO cars_fts(rowid, {cols}) SELECT id, {cols} FROM cars")

        queries = []
        for keyword in ["toyota", "good", "gas"]:
            like = "SELECT COUNT(*) FROM cars WHERE manufacturer LIKE ? OR condition LIKE ? OR fuel LIKE ?"
            fts = "SELECT COUNT(*) FROM cars_fts WHERE cars_fts MATCH ?"
            args = (f"%{keyword}%",) * 3
            fts_args = ("{manufacturer condition fuel} : " + keyword,)
            conn.execute(like, args).fetchone()
            conn.execute(fts, fts_args).fetchone()
            like_times, fts_times = [], []
            for _ in range(50):
                t0 = time.perf_counter(); like_count = conn.execute(like, args).fetchone()[0]; like_times.append((time.perf_counter()-t0)*1000)
                t0 = time.perf_counter(); fts_count = conn.execute(fts, fts_args).fetchone()[0]; fts_times.append((time.perf_counter()-t0)*1000)
            like_ids = {row[0] for row in conn.execute(like.replace("COUNT(*)", "id"), args)}
            fts_ids = {row[0] for row in conn.execute(fts.replace("COUNT(*)", "rowid"), fts_args)}
            queries.append({"keyword": keyword, "LIKE_count": like_count, "LIKE_mean_ms": sum(like_times)/len(like_times), "FTS5_count": fts_count, "FTS5_mean_ms": sum(fts_times)/len(fts_times), "result_sets_equal": like_ids == fts_ids, "repeats": 50, "warmups": 1})

        window_sql = """WITH ranked AS (
            SELECT id, manufacturer, model, price,
                   ROW_NUMBER() OVER (PARTITION BY manufacturer ORDER BY price ASC, id ASC) AS price_rank
            FROM cars WHERE include_in_model = 1
        ) SELECT id, manufacturer, model, price, price_rank FROM ranked WHERE price_rank <= 2 ORDER BY manufacturer, price_rank"""
        pd.read_sql_query(window_sql, conn).to_csv(OUTPUT_DIR / "lowest_price_by_brand.csv", index=False)
    pd.DataFrame(queries).to_csv(OUTPUT_DIR / "fts5_benchmark.csv", index=False)
    print("SQLite database and query outputs created:", db_path)


if __name__ == "__main__":
    main()
