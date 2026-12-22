"""Capture local desktop and narrow viewport previews of the Streamlit app."""
from playwright.sync_api import sync_playwright

from src.data_pipeline import OUTPUT_DIR


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
        page.goto("http://127.0.0.1:8512", wait_until="networkidle")
        page.get_by_text("看见数据，理解车价。", exact=True).wait_for()
        page.get_by_test_id("stMetricValue").first.wait_for()
        page.wait_for_timeout(1500)
        page.screenshot(path=str(OUTPUT_DIR / "preview_overview.png"), full_page=True)
        for label, name, heading in [
            ("车源搜索", "search", "找到值得进一步了解的挂牌。"),
            ("智能估价", "valuation", "让每一次估价，都有数据依据。"),
            ("相似车推荐", "recommendation", "从一辆车，发现更多可比较的选择。"),
        ]:
            page.get_by_test_id("stSidebar").get_by_text(label, exact=True).click()
            page.get_by_text(heading, exact=True).wait_for()
            page.wait_for_timeout(1500)
            page.screenshot(path=str(OUTPUT_DIR / f"preview_{name}.png"), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUTPUT_DIR / "preview_mobile.png"), full_page=True)
        browser.close()
    print("Saved desktop and mobile previews in outputs/")


if __name__ == "__main__":
    main()
