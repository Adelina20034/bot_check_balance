
"""
convert_to_yolo.py - Конвертация с разделением train/val/test
"""

import os
import cv2
import shutil
import random
from tqdm import tqdm

# ============================================
# ПУТИ
# ============================================

HORIZ_DIR = "data/card_aug_horiz"
VERT_DIR = "data/card_aug_vert"
OUTPUT_DIR = "dataset"


HORIZ_ROI = (0.60, 0.02, 0.9, 0.15)
VERT_ROI = (0.77, 0.07, 0.83, 0.33)

# ============================================
# ФУНКЦИИ
# ============================================

def create_yolo_label(img_path, roi_coords, output_path):
    """Создает YOLO формат метки"""
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    
    x1_rel, y1_rel, x2_rel, y2_rel = roi_coords
    
    x_center = (x1_rel + x2_rel) / 2
    y_center = (y1_rel + y2_rel) / 2
    width = x2_rel - x1_rel
    height = y2_rel - y1_rel
    
    with open(output_path, 'w') as f:
        f.write(f"0 {x_center} {y_center} {width} {height}\n")


def prepare_dataset():
    """Подготовка датасета с разделением train/val/test"""
    
    # Создаем папки для train, val, test
    for split in ['train', 'val', 'test']:
        os.makedirs(f"{OUTPUT_DIR}/{split}/images", exist_ok=True)
        os.makedirs(f"{OUTPUT_DIR}/{split}/labels", exist_ok=True)
    
    all_images = []
    
    # Горизонтальные карты
    for fname in os.listdir(HORIZ_DIR):
        if fname.endswith('.jpg'):
            all_images.append(('horiz', os.path.join(HORIZ_DIR, fname), HORIZ_ROI))
    
    # Вертикальные карты
    for fname in os.listdir(VERT_DIR):
        if fname.endswith('.jpg'):
            all_images.append(('vert', os.path.join(VERT_DIR, fname), VERT_ROI))
    
    print(f"Всего изображений: {len(all_images)}")
    
    # Перемешиваем
    random.shuffle(all_images)
    
    # Разделяем: 70% train, 15% val, 15% test
    total = len(all_images)
    train_idx = int(total * 0.7)
    val_idx = int(total * 0.85)  # 70 + 15 = 85%
    
    train_data = all_images[:train_idx]
    val_data = all_images[train_idx:val_idx]
    test_data = all_images[val_idx:]
    
    print(f"Train: {len(train_data)} ({len(train_data)/total*100:.1f}%)")
    print(f"Val:   {len(val_data)} ({len(val_data)/total*100:.1f}%)")
    print(f"Test:  {len(test_data)} ({len(test_data)/total*100:.1f}%)")
    
    # Обрабатываем train
    print("\n📁 Создание train датасета...")
    for card_type, img_path, roi in tqdm(train_data):
        fname = os.path.basename(img_path)
        
        dst_img = f"{OUTPUT_DIR}/train/images/{fname}"
        shutil.copy(img_path, dst_img)
        
        label_name = fname.replace('.jpg', '.txt')
        dst_label = f"{OUTPUT_DIR}/train/labels/{label_name}"
        create_yolo_label(img_path, roi, dst_label)
    
    # Обрабатываем val
    print("\n📁 Создание val датасета...")
    for card_type, img_path, roi in tqdm(val_data):
        fname = os.path.basename(img_path)
        
        dst_img = f"{OUTPUT_DIR}/val/images/{fname}"
        shutil.copy(img_path, dst_img)
        
        label_name = fname.replace('.jpg', '.txt')
        dst_label = f"{OUTPUT_DIR}/val/labels/{label_name}"
        create_yolo_label(img_path, roi, dst_label)
    
    # Обрабатываем test
    print("\n📁 Создание test датасета...")
    for card_type, img_path, roi in tqdm(test_data):
        fname = os.path.basename(img_path)
        
        dst_img = f"{OUTPUT_DIR}/test/images/{fname}"
        shutil.copy(img_path, dst_img)
        
        label_name = fname.replace('.jpg', '.txt')
        dst_label = f"{OUTPUT_DIR}/test/labels/{label_name}"
        create_yolo_label(img_path, roi, dst_label)
    
    # Создаем dataset.yaml с test секцией
    yaml_content = f"""
path: {os.path.abspath(OUTPUT_DIR)}
train: train/images
val: val/images
test: test/images

nc: 1
names: ['card_number']
"""
    with open(f"{OUTPUT_DIR}/dataset.yaml", 'w') as f:
        f.write(yaml_content)
    
    print(f"\n✅ Датсает готов в папке {OUTPUT_DIR}")
    print(f"   Всего: {len(all_images)} изображений")
    print(f"   Train: {len(train_data)}")
    print(f"   Val:   {len(val_data)}")
    print(f"   Test:  {len(test_data)}")


def validate_test_set():
    """Проверка тестовой выборки"""
    test_dir = f"{OUTPUT_DIR}/test/images"
    if not os.path.exists(test_dir):
        print("❌ Тестовая выборка не найдена")
        return
    
    test_images = [f for f in os.listdir(test_dir) if f.endswith('.jpg')]
    print(f"\n📸 Тестовая выборка: {len(test_images)} изображений")
    
    # Пример первых 5 изображений
    print("\nПримеры из тестовой выборки:")
    for img_name in test_images[:5]:
        print(f"   - {img_name}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Проверить тестовую выборку')
    args = parser.parse_args()
    
    if args.check:
        validate_test_set()
    else:
        prepare_dataset()