from ultralytics import YOLO
import cv2
import pytesseract
import numpy as np
import os
import glob
import time

pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"


def log_recognition(image_path: str, card_number: str, log_path: str = "card_recognition_log.txt"):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"{ts}\t{os.path.basename(image_path)}\t{card_number}\n"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line)


def ocr_roi_improved(roi, is_horizontal=True, debug_name=None):
    if len(roi.shape) == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    if not is_horizontal:
        roi = cv2.rotate(roi, cv2.ROTATE_90_COUNTERCLOCKWISE)

    scale = 5
    roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    roi = cv2.GaussianBlur(roi, (3, 3), 0)
    _, roi_bin = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((2, 2), np.uint8)
    roi_bin = cv2.morphologyEx(roi_bin, cv2.MORPH_CLOSE, kernel)

    if debug_name:
        cv2.imwrite(debug_name, roi_bin)

    psm = 7 if is_horizontal else 8
    text = pytesseract.image_to_string(
        roi_bin,
        config=(
            f"--oem 3 "
            f"--psm {psm} "
            "-c tessedit_char_whitelist=0123456789 "
            "-c classify_bln_numeric_mode=1"
        )
    )

    pred = ''.join(filter(str.isdigit, text))
    return pred


def load_detector():
    model_paths = ["detector_training/card_detector/weights/best.pt"]
    for path in model_paths:
        if os.path.exists(path):
            print(f"✅ Загружена модель: {path}")
            return YOLO(path)

    found = glob.glob("**/best.pt", recursive=True)
    if found:
        print(f"✅ Найдено: {found[0]}")
        return YOLO(found[0])

    print("❌ Модель не найдена!")
    return None


def expand_roi_smart(x1, y1, x2, y2, img, is_horizontal):
    h, w = img.shape[:2]
    current_w = x2 - x1
    current_h = y2 - y1

    if is_horizontal:
        new_w = int(current_w * 1.2)
        new_h = int(current_h * 1.1)
    else:
        new_w = int(current_w * 1.5)
        new_h = int(current_h * 1.2)

    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    new_x1 = max(0, center_x - new_w // 2)
    new_x2 = min(w, center_x + new_w // 2)
    new_y1 = max(0, center_y - new_h // 2)
    new_y2 = min(h, center_y + new_h // 2)

    if is_horizontal and (x1 - new_x1) < 20:
        new_x1 = max(0, new_x1 - 20)

    return new_x1, new_y1, new_x2, new_y2


def recognize_card_yolo(image_path, detector=None, debug=False, log_result=True):
    if detector is None:
        detector = load_detector()
        if detector is None:
            return None

    img = cv2.imread(image_path)
    if img is None:
        return None

    results = detector(img)
    boxes = results[0].boxes

    if len(boxes) == 0:
        return None

    best = boxes[0]
    for box in boxes:
        if box.conf[0] > best.conf[0]:
            best = box

    x1, y1, x2, y2 = map(int, best.xyxy[0].tolist())
    confidence = best.conf[0].item()

    h, w = img.shape[:2]
    is_horizontal = (w > h)

    roi_width = x2 - x1
    need_expand = False

    if is_horizontal and roi_width < 300:
        need_expand = True
        if debug:
            print(f"  📐 Расширяем горизонтальный ROI: {roi_width}px -> {int(roi_width*1.2)}px")
    elif not is_horizontal and roi_width < 100:
        need_expand = True
        if debug:
            print(f"  📐 Расширяем вертикальный ROI: {roi_width}px -> {int(roi_width*1.5)}px")

    if need_expand:
        x1, y1, x2, y2 = expand_roi_smart(x1, y1, x2, y2, img, is_horizontal)

    roi = img[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    is_horizontal = (w > h)

    if debug:
        print(f"  ✅ Детекция: {confidence:.2f}, ROI: {w}x{h}, {'гориз' if is_horizontal else 'верт'}")

    number = ocr_roi_improved(roi, is_horizontal=is_horizontal)

    if number and len(number) > 10:
        number = number[:10]

    if log_result and number:
        log_recognition(image_path, number)

    return number


def evaluate_on_real_photos():
    """
    Оценка точности распознавания на реальных фото
    (файлы должны иметь формат: индекс_НОМЕР.jpg, например 0001_1234567890.jpg)
    """
    detector = load_detector()
    if detector is None:
        return
    
    # Папка с тестовыми изображениями (копия из dataset/test/images)
    test_dir = "dataset/test/images"
    
    # Находим все изображения с правильным форматом имени
    images = []
    for fname in os.listdir(test_dir):
        if fname.endswith('.jpg') and '_' in fname:
            # Извлекаем правильный номер из имени файла
            true_number = fname.split('_')[1].replace('.jpg', '')
            images.append((fname, true_number))
    
    if not images:
        print("❌ Нет изображений в формате 'индекс_НОМЕР.jpg' в папке real_photos/")
        print("   Скопируйте файлы из dataset/test/images/ в real_photos/")
        return
    
    print(f"\n{'='*60}")
    print(f"ОЦЕНКА НА РЕАЛЬНЫХ ФОТО ({len(images)} изображений)")
    print(f"{'='*60}")
    
    results = []
    correct = 0
    
    for fname, true_number in images:
        img_path = os.path.join(test_dir, fname)
        print(f"\n📸 {fname}")
        print(f"   Ожидаемый номер: {true_number}")
        
        recognized = recognize_card_yolo(img_path, detector, debug=False, log_result=False)
        print(f"   Распознанный:    {recognized}")
        
        is_correct = (recognized == true_number)
        if is_correct:
            correct += 1
            print(f"   ✅ Верно")
        else:
            print(f"   ❌ НЕВЕРНО")
        
        results.append({
            'image': fname,
            'expected': true_number,
            'recognized': recognized,
            'correct': is_correct
        })
    
    # Статистика
    total = len(results)
    accuracy = correct / total if total > 0 else 0
    
    print(f"\n{'='*60}")
    print("📊 РЕЗУЛЬТАТЫ")
    print(f"{'='*60}")
    print(f"Всего тестов:     {total}")
    print(f"Успешно:          {correct}")
    print(f"Ошибок:           {total - correct}")
    print(f"ТОЧНОСТЬ:         {accuracy*100:.2f}%")
    
    # Сохраняем результаты
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv('evaluation_results.csv', index=False)
    print(f"\n📁 Результаты сохранены в evaluation_results.csv")
    
    return accuracy, results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluate', action='store_true', help='Оценка точности на реальных фото')
    parser.add_argument('--image', type=str, help='Распознать одно изображение')
    
    args = parser.parse_args()
    
    if args.evaluate:
        evaluate_on_real_photos()
    elif args.image:
        det = load_detector()
        num = recognize_card_yolo(args.image, det, debug=True)
        print(f"\nНОМЕР: {num}")
    else:
        det = load_detector()
        num = recognize_card_yolo("real_photos/card_v.jpg", det, debug=True)
        print(f"\nНОМЕР: {num}")