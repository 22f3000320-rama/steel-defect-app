"""Open the Streamlit app in a real (headless) browser so it counts as a visit.

A plain HTTP request does not count: Streamlit only sees a visit when a browser runs the page.
If the app is asleep, click the wake-up button. Run by .github/workflows/keep-awake.yml.
"""
from playwright.sync_api import sync_playwright

URL = "https://steel-defect-22f3000320.streamlit.app/"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
    page.wait_for_timeout(10_000)                      # let the app (or the sleep screen) appear

    wake = page.get_by_role("button", name="Yes, get this app back up")
    if wake.count() > 0:
        print("The app was asleep: clicking the wake-up button")
        wake.first.click()
        page.wait_for_timeout(120_000)                 # give it time to start
    else:
        print("The app is awake")
        page.wait_for_timeout(30_000)                  # stay a little so the visit counts

    print("Page title:", page.title())
    browser.close()
