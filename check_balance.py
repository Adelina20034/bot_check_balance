
"""
check_balance.py - Проверка баланса транспортной карты
С полной маскировкой Selenium, защитой от rate limiting и ротацией параметров
"""

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.action_chains import ActionChains
import time
import os
import requests
import torch
import random
import json
from datetime import datetime
from PIL import Image
from torchvision import transforms

from captcha.model import CaptchaCNN


# =========================
# ГЛОБАЛЬНЫЕ НАСТРОЙКИ ДЛЯ ЗАЩИТЫ
# =========================

# Файл для сохранения времени последних запросов
REQUEST_LOG_FILE = "request_log.json"

# Минимальное время между запросами (в секундах)
MIN_REQUEST_INTERVAL = 0  # 1.5 минуты

# Максимальное время между запросами
MAX_REQUEST_INTERVAL = 0  # 3 минуты

# Ротация User-Agent
USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
]

# Ротация Accept-Language
ACCEPT_LANGUAGES = [
    'ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7',
    'ru,en-US;q=0.9,en;q=0.8',
    'ru-RU,ru;q=0.9,en;q=0.8',
    'ru-RU,ru;q=0.8,en-US;q=0.5,en;q=0.3',
]

# Ротация разрешений экрана
WINDOW_SIZES = [
    (1920, 1080),
    (1366, 768),
    (1536, 864),
    (1440, 900),
    (1600, 900),
]

# Ротация количества ядер процессора
HARDWARE_CONCURRENCY = [4, 6, 8, 10, 12, 16]

# Ротация объема памяти (GB)
DEVICE_MEMORY = [4, 8, 16, 32]


# =========================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ДЛЯ ЗАЩИТЫ
# =========================

def load_request_log():
    """Загружает лог запросов из файла"""
    if os.path.exists(REQUEST_LOG_FILE):
        with open(REQUEST_LOG_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"last_request_time": None, "daily_count": 0, "last_date": None}


def save_request_log(log_data):
    """Сохраняет лог запросов в файл"""
    with open(REQUEST_LOG_FILE, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)


def can_make_request():
    """Проверяет, можно ли делать новый запрос"""
    log = load_request_log()
    
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    
    # Сброс дневного счетчика
    if log["last_date"] != today:
        log["daily_count"] = 0
        log["last_date"] = today
    
    # Проверка интервала между запросами
    if log["last_request_time"]:
        last_time = datetime.fromisoformat(log["last_request_time"])
        elapsed = (now - last_time).total_seconds()
        
        if elapsed < MIN_REQUEST_INTERVAL:
            wait_time = MIN_REQUEST_INTERVAL - elapsed
            return False, wait_time
    
    # Проверка дневного лимита (максимум 10 запросов в день)
    if log["daily_count"] >= 10:
        return False, None
    
    return True, None


def record_request():
    """Записывает факт выполнения запроса"""
    log = load_request_log()
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    
    log["last_request_time"] = now.isoformat()
    
    if log["last_date"] != today:
        log["daily_count"] = 1
        log["last_date"] = today
    else:
        log["daily_count"] += 1
    
    save_request_log(log)


def get_random_delay():
    """Возвращает случайную задержку между запросами"""
    return random.uniform(MIN_REQUEST_INTERVAL, MAX_REQUEST_INTERVAL)


def human_delay(min_seconds=0.5, max_seconds=1.5):
    """Случайная задержка как у человека"""
    time.sleep(random.uniform(min_seconds, max_seconds))


def human_type(element, text, min_delay=0.05, max_delay=0.15):
    """Ввод текста с задержкой между символами как у человека"""
    element.clear()
    for char in text:
        element.send_keys(char)
        time.sleep(random.uniform(min_delay, max_delay))


def random_mouse_move(driver, element):
    """Случайное движение мыши к элементу"""
    actions = ActionChains(driver)
    offset_x = random.randint(-15, 15)
    offset_y = random.randint(-15, 15)
    actions.move_to_element_with_offset(element, offset_x, offset_y).perform()
    human_delay(0.2, 0.5)
    actions.move_to_element(element).perform()
    human_delay(0.1, 0.3)


def random_scroll(driver):
    """Случайный скролл страницы"""
    scroll_positions = [
        "window.scrollTo(0, document.body.scrollHeight/3);",
        "window.scrollTo(0, document.body.scrollHeight/2);",
        "window.scrollTo(0, document.body.scrollHeight*0.7);",
        "window.scrollTo(0, 0);",
    ]
    driver.execute_script(random.choice(scroll_positions))
    human_delay(0.3, 0.8)


def add_stealth_scripts(driver, user_id=None):
    """Добавляет скрипты для маскировки Selenium с ротацией параметров"""
    
    # Случайные параметры для этой сессии
    hardware_concurrency = random.choice(HARDWARE_CONCURRENCY)
    device_memory = random.choice(DEVICE_MEMORY)
    
    # 1. Скрываем webdriver
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
    
    # 2. Маскируем plugins (разное количество в разных сессиях)
    plugins_count = random.randint(5, 8)
    driver.execute_script(f"""
        Object.defineProperty(navigator, 'plugins', {{
            get: () => Array({plugins_count}).fill(null).map((_, i) => ({{
                name: 'Plugin ' + i,
                filename: 'plugin' + i + '.dll',
                description: 'Plugin description ' + i,
                length: 1
            }}))
        }});
    """)
    
    # 3. Маскируем languages
    languages = ['ru-RU', 'ru', 'en-US', 'en']
    random.shuffle(languages)
    driver.execute_script(f"""
        Object.defineProperty(navigator, 'languages', {{
            get: () => {languages}
        }});
    """)
    
    # 4. Добавляем WebGL vendor (рандомный)
    webgl_vendors = [
        'Intel Inc.', 'NVIDIA Corporation', 'Advanced Micro Devices, Inc.',
        'Google Inc. (Intel)', 'Apple Inc.'
    ]
    webgl_vendor = random.choice(webgl_vendors)
    webgl_renderer = f"{webgl_vendor} OpenGL Engine"
    
    driver.execute_script(f"""
        const getParameter = WebGLRenderingContext.prototype.getParameter;
        WebGLRenderingContext.prototype.getParameter = function(parameter) {{
            if (parameter === 37445) {{
                return '{webgl_vendor}';
            }}
            if (parameter === 37446) {{
                return '{webgl_renderer}';
            }}
            return getParameter(parameter);
        }};
    """)
    
    # 5. Маскируем hardwareConcurrency
    driver.execute_script(f"""
        Object.defineProperty(navigator, 'hardwareConcurrency', {{
            get: () => {hardware_concurrency}
        }});
    """)
    
    # 6. Маскируем deviceMemory
    driver.execute_script(f"""
        Object.defineProperty(navigator, 'deviceMemory', {{
            get: () => {device_memory}
        }});
    """)
    
    # 7. Маскируем platform
    platforms = ['Win32', 'Win64', 'Linux x86_64', 'MacIntel']
    driver.execute_script(f"""
        Object.defineProperty(navigator, 'platform', {{
            get: () => '{random.choice(platforms)}'
        }});
    """)
    
    # 8. Убираем следы CDP
    driver.execute_script("""
        delete window.cdc_adoQpoasnfa76pfcZLmcfl_Array;
        delete window.cdc_adoQpoasnfa76pfcZLmcfl_Promise;
        delete window.cdc_adoQpoasnfa76pfcZLmcfl_Symbol;
    """)
    
    # 9. Добавляем случайные WebGL параметры
    driver.execute_script("""
        const originalGetParameter = WebGLRenderingContext.prototype.getParameter;
        WebGLRenderingContext.prototype.getParameter = function(parameter) {
            if (parameter === 3415) {  // MAX_VERTEX_ATTRIBS
                return Math.floor(Math.random() * (16 - 8 + 1) + 8);
            }
            if (parameter === 36347) {  // MAX_TEXTURE_SIZE
                return Math.floor(Math.random() * (16384 - 4096 + 1) + 4096);
            }
            return originalGetParameter(parameter);
        };
    """)


def create_stealth_driver(user_id=None):
    """Создает driver с полной маскировкой и ротацией параметров"""
    
    options = Options()
    
    # === МАСКИРОВКА ЧЕРЕЗ ОПЦИИ ===
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option('useAutomationExtension', False)
    options.add_argument("--disable-blink-features=AutomationControlled")
    
    # Рандомный User-Agent
    user_agent = random.choice(USER_AGENTS)
    options.add_argument(f"user-agent={user_agent}")
    
    # Рандомный Accept-Language
    accept_lang = random.choice(ACCEPT_LANGUAGES)
    options.add_argument(f"--lang={accept_lang.split(',')[0]}")
    options.add_argument(f"--accept-lang={accept_lang}")
    
    # Рандомный размер окна
    window_size = random.choice(WINDOW_SIZES)
    options.add_argument(f"--window-size={window_size[0]},{window_size[1]}")
    options.add_argument("--start-maximized")
    
    # Отключаем уведомления и автоматизацию
    options.add_argument("--disable-notifications")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-web-security")
    
    # Кэшируем в память, а не на диск (для чистоты сессии)
    options.add_argument("--disk-cache-size=0")
    options.add_argument("--media-cache-size=0")
    
    # Режим инкогнито для каждой сессии
    options.add_argument("--incognito")
    
    # Отключаем автоматические расширения
    options.add_argument("--disable-extensions")
    
    # Создаем driver
    driver = webdriver.Chrome(options=options)
    
    # Удаляем все cookies
    driver.delete_all_cookies()
    
    # Применяем скрипты маскировки
    add_stealth_scripts(driver, user_id)
    
    # Устанавливаем дополнительные заголовки через CDP
    driver.execute_cdp_cmd('Network.setUserAgentOverride', {
        "userAgent": user_agent,
        "acceptLanguage": accept_lang,
        "platform": driver.execute_script("return navigator.platform")
    })
    
    # Случайная задержка перед началом работы
    human_delay(0.5, 1.5)
    
    return driver


# =========================
# ОСНОВНЫЕ ФУНКЦИИ
# =========================

def predict_captcha_from_image(img_element, driver, model_path="captcha/models/captcha_model_best.pth"):
    """Распознает капчу с веб-страницы используя нейросеть"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = CaptchaCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    captcha_url = img_element.get_attribute('src')
    
    # Рандомные заголовки для запроса капчи
    headers = {
        'User-Agent': random.choice(USER_AGENTS),
        'Accept': 'image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8',
        'Accept-Language': random.choice(ACCEPT_LANGUAGES),
        'Cache-Control': 'no-cache',
        'Referer': 'https://public-transport.tatar/tkstatus/default.aspx',
    }
    
    response = requests.get(captcha_url, headers=headers)
    temp_image_path = f"temp_captcha_{random.randint(1000, 9999)}.png"
    
    with open(temp_image_path, 'wb') as f:
        f.write(response.content)
    
    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((70, 220)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    img = Image.open(temp_image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img)
        pred = output.argmax(dim=2)[0]
    
    captcha_text = ''.join(str(d.item()) for d in pred)
    
    # Удаляем временный файл
    if os.path.exists(temp_image_path):
        os.remove(temp_image_path)
    
    return captcha_text


def check_balance(card_number: str, max_retries=2) -> str:
    """
    Проверяет баланс транспортной карты с полной защитой от блокировки
    card_number: 10-значный номер карты
    """
    
    # Проверяем, можно ли делать запрос
    can_request, wait_time = can_make_request()
    
    if not can_request:
        if wait_time:
            return f"⏳ Слишком частые запросы. Подождите {wait_time:.0f} секунд перед следующим запросом."
        else:
            return "⚠️ Достигнут дневной лимит запросов (10). Попробуйте завтра."
    
    for attempt in range(max_retries):
        driver = None
        
        try:
            print(f"\n{'='*60}")
            print(f"🔄 Попытка {attempt + 1}/{max_retries} для карты {card_number}")
            print(f"⏰ Время: {datetime.now().strftime('%H:%M:%S')}")
            print(f"{'='*60}")
            
            # Создаем новый driver с уникальными параметрами
            driver = create_stealth_driver(user_id=card_number)
            
            # Переходим на сайт
            driver.get("https://public-transport.tatar/tkstatus/default.aspx")
            
            # Имитация человеческого поведения
            random_scroll(driver)
            human_delay(1.5, 2.5)
            
            # 1. Ввод номера карты
            card_input = WebDriverWait(driver, 15).until(
                EC.presence_of_element_located((By.ID, "cardnum"))
            )
            random_mouse_move(driver, card_input)
            card_input.click()
            human_delay(0.3, 0.7)
            
            human_type(card_input, card_number, 0.08, 0.18)
            human_delay(0.5, 1.2)
            
            # 2. Поиск капчи
            captcha_img = WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.XPATH, "//img[contains(@src, 'CaptchaImage')]"))
            )
            
            # Иногда кликаем на капчу для обновления
            if random.random() < 0.3:  # 30% шанс обновить капчу
                captcha_img.click()
                human_delay(0.5, 1)
                # Ждем новую капчу
                time.sleep(1)
            
            print(f"🔍 Распознаю капчу...")
            captcha_text = predict_captcha_from_image(captcha_img, driver)
            print(f"✅ Распознанный текст капчи: {captcha_text}")
            
            # 3. Вводим капчу
            captcha_input = driver.find_element(By.ID, "checkcode")
            random_mouse_move(driver, captcha_input)
            captcha_input.click()
            human_delay(0.3, 0.6)
            
            human_type(captcha_input, captcha_text, 0.1, 0.22)
            human_delay(0.5, 1.2)
            
            # 4. Нажимаем кнопку
            submit_button = driver.find_element(By.ID, "Button2")
            random_mouse_move(driver, submit_button)
            human_delay(0.2, 0.5)
            submit_button.click()
            
            # Ждем результат с имитацией человеческого ожидания
            for _ in range(random.randint(3, 6)):
                human_delay(0.8, 1.2)
                # Иногда скроллим во время ожидания
                if random.random() < 0.2:
                    random_scroll(driver)
            
            # 5. Проверяем результат
            page_source = driver.page_source
            
            if "Код проверки введен с ошибкой" in page_source:
                print(f"❌ Капча не принята (попытка {attempt + 1})")
                driver.quit()
                
                if attempt < max_retries - 1:
                    # Большая пауза перед следующей попыткой
                    wait_time = random.uniform(30, 60)
                    print(f"⏳ Ждем {wait_time:.0f} секунд перед следующей попыткой...")
                    time.sleep(wait_time)
                continue
            
            # 6. Ищем баланс
            cells = driver.find_elements(By.CSS_SELECTOR, "td.FieldValue")
            
            for c in cells:
                txt = c.text.strip()
                if "тар.ед" in txt:
                    result = f"💰 {txt}"
                    print(f"✅ {result}")
                    
                    # Записываем успешный запрос
                    record_request()
                    
                    # Делаем паузу перед закрытием браузера
                    human_delay(1, 2)
                    
                    # Важно: большая задержка после успешного запроса
                    cooldown = get_random_delay()
                    print(f"⏳ Кулдаун перед следующим запросом: {cooldown:.0f} секунд")
                    time.sleep(cooldown)
                    
                    return result
            
            # Если баланс не найден, но нет ошибки капчи
            all_values = " | ".join(c.text.strip() for c in cells)
            if all_values:
                result = f"📋 Информация: {all_values}"
                print(f"ℹ️ {result}")
                record_request()
                return result
            
            return "❌ Баланс не найден"
            
        except Exception as e:
            print(f"❌ Ошибка в попытке {attempt + 1}: {e}")
            if driver:
                driver.quit()
            
            if attempt < max_retries - 1:
                wait_time = random.uniform(45, 90)
                print(f"⏳ Ждем {wait_time:.0f} секунд перед следующей попыткой...")
                time.sleep(wait_time)
            else:
                return f"❌ Ошибка после {max_retries} попыток: {str(e)[:150]}"
    
    return "❌ Не удалось получить баланс после всех попыток"


def reset_rate_limit():
    """Сбрасывает ограничения (для отладки)"""
    if os.path.exists(REQUEST_LOG_FILE):
        os.remove(REQUEST_LOG_FILE)
        print("✅ Лог запросов сброшен")
    else:
        print("ℹ️ Лог запросов не найден")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--reset":
        reset_rate_limit()
        sys.exit(0)
    
    num = input("Введите номер карты: ")
    result = check_balance(num)
    print("\n" + "="*60)
    print(result)
    print("="*60)