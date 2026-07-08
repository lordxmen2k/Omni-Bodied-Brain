from playwright.sync_api import sync_playwright
from pathlib import Path

out = Path(r"G:\AI_Research_Only\Robot Brain\omnibrain\logs\hub_landing.png")

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1000, "height": 600})
    page.goto("http://127.0.0.1:8000/")
    page.wait_for_load_state("networkidle")
    page.screenshot(path=str(out), full_page=True)
    browser.close()

print(f"Saved: {out}")