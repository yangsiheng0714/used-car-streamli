"""Exercise the actual Streamlit buttons and verify persistence, then remove test rows."""
import json
import sqlite3

from streamlit.testing.v1 import AppTest

from src.build_database import main as initialize_database
from src.data_pipeline import OUTPUT_DIR, ROOT


def snapshot():
    with sqlite3.connect(OUTPUT_DIR / "cars.db") as conn:
        return {
            table: conn.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()
            for table in ("favorites", "browsing_history")
        }


def main():
    before = snapshot()
    created = {}
    report = {"method": "Streamlit AppTest actual button callbacks"}
    try:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        assert not app.exception, str(app.exception)
        app.sidebar.radio[0].set_value("车辆详情").run()
        assert not app.exception, str(app.exception)
        for label in ("收藏此挂牌", "记录浏览"):
            next(button for button in app.button if button.label == label).click().run()
            assert not app.exception, str(app.exception)
        written = snapshot()
        for table in before:
            old_ids = {row[0] for row in before[table]}
            created[table] = [row for row in written[table] if row[0] not in old_ids]
            assert len(created[table]) == 1, (table, created[table])
        initialize_database()
        assert snapshot() == written, "Initialization changed user records"
        with sqlite3.connect(OUTPUT_DIR / "cars.db") as conn:
            assert not conn.execute("PRAGMA foreign_key_check").fetchall()
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        report.update(buttons_passed=True, records_survive_initialization=True)
    finally:
        # Remove only rows added during this test, including when a later assertion fails.
        current = snapshot()
        with sqlite3.connect(OUTPUT_DIR / "cars.db") as conn:
            for table in before:
                original_ids = {row[0] for row in before[table]}
                added = [row[0] for row in current[table] if row[0] not in original_ids]
                conn.executemany(f"DELETE FROM {table} WHERE id = ?", [(i,) for i in added])
        report["test_records_removed"] = snapshot() == before
        (OUTPUT_DIR / "database_actions_verification.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
