"""Screenshot the hub and quadruped dashboards."""
from playwright.sync_api import sync_playwright
from pathlib import Path

OUT = Path(r"G:\AI_Research_Only\Robot Brain\omnibrain\logs\dashboard_screenshots")
OUT.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1280, "height": 720})

    # Hub
    page.goto("http://127.0.0.1:8000/")
    page.wait_for_load_state("networkidle")
    page.screenshot(path=str(OUT / "01_hub.png"), full_page=True)
    print(f"saved: {OUT / '01_hub.png'}")

    # Quadruped initial state (idle, at start)
    page.goto("http://127.0.0.1:8000/quadruped/")
    page.wait_for_timeout(2500)  # skip networkidle; polling is continuous
    page.screenshot(path=str(OUT / "02_quadruped_idle.png"), full_page=True)
    print(f"saved: {OUT / '02_quadruped_idle.png'}")

    browser.close()