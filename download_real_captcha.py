# download_real_captcha.py

import os
import time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options

URL = "https://public-transport.tatar/tkstatus/default.aspx"
OUT_DIR = "data/captcha_real/raw"

def main(n_samples=100):
    os.makedirs(OUT_DIR, exist_ok=True)

    options = Options()
    # options.add_argument("--headless=new")  # можно включить, но для отладки лучше видеть окно
    driver = webdriver.Chrome(options=options)

    try:
        for i in range(n_samples):
            driver.get(URL)
            time.sleep(1)  # дать странице прогрузиться

            # ищем <img src="CaptchaImage.axd?guid=...">
            img = driver.find_element(By.XPATH, "//img[contains(@src, 'CaptchaImage.axd')]")
            fname = os.path.join(OUT_DIR, f"real_{i:04d}.png")
            img.screenshot(fname)
            print("saved", fname)

            # можно добавить паузу, чтобы не спамить сайт слишком быстро
            time.sleep(0.5)

    finally:
        driver.quit()

if __name__ == "__main__":
    main(60)  # например, 150 капч