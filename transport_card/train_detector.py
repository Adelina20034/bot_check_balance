
"""
train_detector.py - Обучение детектора номера карты
"""

from ultralytics import YOLO
import os
from datetime import datetime


def train():
    # Проверяем наличие датасета
    if not os.path.exists("dataset/dataset.yaml"):
        print("❌ Сначала запустите convert_to_yolo.py")
        return
    
    print("🚀 Начинаем обучение детектора...")
    print(f"⏱️ Время начала: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Загружаем предобученную модель
    model = YOLO('yolov8n.pt')
    
    # Обучение
    results = model.train(
        data='dataset/dataset.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        device='cuda',
        workers=0,
        patience=10,
        project='.',
        name='detector_training/card_detector',
        exist_ok=True,
        verbose=True,
        plots=False,
        val=True,
    )
    
    # ========== ВАЛИДАЦИЯ НА VAL ==========
    print("\n" + "="*60)
    print("ВАЛИДАЦИЯ НА VAL НАБОРЕ")
    print("="*60)
    
    val_metrics = model.val(
        data='dataset/dataset.yaml',
        conf=0.25,
        iou=0.45,
        device='cuda',
    )
    
    val_mAP50 = val_metrics.box.map50
    val_mAP = val_metrics.box.map
    val_precision = val_metrics.box.mp
    val_recall = val_metrics.box.mr
    
    print(f"mAP50:      {val_mAP50:.4f}")
    print(f"mAP50-95:   {val_mAP:.4f}")
    print(f"Precision:  {val_precision:.4f}")
    print(f"Recall:     {val_recall:.4f}")
    
    # ========== ТЕСТИРОВАНИЕ НА TEST ==========
    print("\n" + "="*60)
    print("ФИНАЛЬНАЯ ОЦЕНКА НА TEST НАБОРЕ")
    print("="*60)
    
    test_mAP50 = 0
    test_mAP = 0
    test_precision = 0
    test_recall = 0
    
    if os.path.exists("dataset/test/images"):
        test_metrics = model.val(
            data='dataset/dataset.yaml',
            split='test',
            conf=0.25,
            iou=0.45,
            device='cuda',
        )
        
        test_mAP50 = test_metrics.box.map50
        test_mAP = test_metrics.box.map
        test_precision = test_metrics.box.mp
        test_recall = test_metrics.box.mr
        
        print(f"mAP50:      {test_mAP50:.4f}")
        print(f"mAP50-95:   {test_mAP:.4f}")
        print(f"Precision:  {test_precision:.4f}")
        print(f"Recall:     {test_recall:.4f}")
    else:
        print("⚠️ Test выборка не найдена (создайте её в convert_to_yolo.py)")
    
    # Сохраняем результаты в файл
    with open("detector_training/card_detector/test_results.txt", "w", encoding="utf-8") as f:
        f.write(f"Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model: detector_training/card_detector/weights/best.pt\n\n")
        f.write("VALIDATION RESULTS:\n")
        f.write(f"mAP50:      {val_mAP50:.4f}\n")
        f.write(f"mAP50-95:   {val_mAP:.4f}\n")
        f.write(f"Precision:  {val_precision:.4f}\n")
        f.write(f"Recall:     {val_recall:.4f}\n\n")
        f.write("TEST RESULTS:\n")
        f.write(f"mAP50:      {test_mAP50:.4f}\n")
        f.write(f"mAP50-95:   {test_mAP:.4f}\n")
        f.write(f"Precision:  {test_precision:.4f}\n")
        f.write(f"Recall:     {test_recall:.4f}\n")
    
    print("\n" + "="*60)
    print("✅ ОБУЧЕНИЕ И ОЦЕНКА ЗАВЕРШЕНЫ!")
    print("="*60)
    print(f"📁 Модель: detector_training/card_detector/weights/best.pt")
    print(f"📊 Метрики: detector_training/card_detector/test_results.txt")


if __name__ == "__main__":
    train()