import base64
import os
from patchright.sync_api import sync_playwright

LOGIN_URL = "https://divar.ir/s/tehran"
OUT_DIR = os.path.join("..", "local_secrets")
os.makedirs(OUT_DIR, exist_ok=True)
STORAGE_OUT = os.path.join(OUT_DIR, "storage_state.json")
B64_OUT = os.path.join(OUT_DIR, "session_b64.txt")

try:
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=False, channel="chrome")
        except Exception:
            browser = p.chromium.launch(headless=False)

        context = browser.new_context(viewport={"width": 1366, "height": 768}, locale="fa-IR")
        page = context.new_page()
        page.goto(LOGIN_URL)

        input("بعد از اینکه کامل لاگین کردی، برگرد به این پنجره سیاه و Enter بزن...")

        context.storage_state(path=STORAGE_OUT)
        browser.close()

    with open(STORAGE_OUT, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    with open(B64_OUT, "w", encoding="utf-8") as f:
        f.write(b64)

    print(f"انجام شد! فایل نشست با موفقیت در {B64_OUT} ذخیره شد (خارج از ریپوی عمومی).")

except Exception as e:
    print("خطا رخ داد:", e)

input("برای بستن این پنجره Enter بزن...")
