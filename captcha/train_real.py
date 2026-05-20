import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import csv

from dataset import CaptchaDataset
from model import CaptchaCNN


def train_real():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = CaptchaDataset("../data/captcha_real/train")
    val_ds = CaptchaDataset("../data/captcha_real/val")
    test_ds = CaptchaDataset("../data/captcha_real/test")

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = CaptchaCNN().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)

    num_epochs = 200
    best_full_acc = 0.0
    
    # ========== МАССИВЫ ДЛЯ ГРАФИКОВ И СОХРАНЕНИЯ ==========
    epochs_list = []
    train_losses = []
    val_char_accs = []
    val_full_accs = []
    # ======================================================
    
    # ========== СОЗДАЕМ CSV ФАЙЛ И ЗАПИСЫВАЕМ ЗАГОЛОВОК ==========
    csv_file = open("training_results.csv", "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    
    # Заголовки столбцов
    csv_writer.writerow([
        "epoch", 
        "train_loss", 
        "val_char_acc", 
        "val_full_acc"
    ])
    # ============================================================
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = 0
            for i in range(model.num_chars):
                loss += criterion(outputs[:, i, :], labels[:, i])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # валидация
        model.eval()
        char_correct = 0
        char_total = 0
        full_correct = 0
        full_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                preds = outputs.argmax(dim=2)

                char_correct += (preds == labels).sum().item()
                char_total += labels.numel()
                full_correct += (preds == labels).all(dim=1).sum().item()
                full_total += labels.size(0)

        char_acc = char_correct / char_total if char_total > 0 else 0.0
        full_acc = full_correct / full_total if full_total > 0 else 0.0

        # ========== СОХРАНЯЕМ В МАССИВЫ ==========
        epochs_list.append(epoch + 1)
        train_losses.append(total_loss)
        val_char_accs.append(char_acc)
        val_full_accs.append(full_acc)
        
        # ========== СОХРАНЯЕМ В CSV (каждую эпоху) ==========
        csv_writer.writerow([
            epoch + 1,           # epoch
            round(total_loss, 4), # train_loss
            round(char_acc, 4),   # val_char_acc
            round(full_acc, 4)    # val_full_acc
        ])
        csv_file.flush()  # сразу сохраняем на диск
        # ===================================================
        
        if full_acc > best_full_acc:
            best_full_acc = full_acc
            torch.save(model.state_dict(), "models/captcha_model_best.pth")
            print(">>> New best model saved, full_acc =", best_full_acc)

        print(
            f"Epoch {epoch+1}/{num_epochs} "
            f"Train loss: {total_loss:.4f} "
            f"Val char acc: {char_acc:.4f}, Val full acc: {full_acc:.4f}"
        )

    # ========== ЗАКРЫВАЕМ CSV ФАЙЛ ==========
    csv_file.close()
    
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/captcha_model_real.pth")

    # ========== ТЕСТИРОВАНИЕ ==========
    print("\n" + "="*60)
    print("ФИНАЛЬНАЯ ОЦЕНКА НА TEST НАБОРЕ")
    print("="*60)
    
    model.load_state_dict(torch.load("models/captcha_model_best.pth", map_location=device))
    model.eval()
    
    test_char_correct = 0
    test_char_total = 0
    test_full_correct = 0
    test_full_total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            preds = outputs.argmax(dim=2)
            
            test_char_correct += (preds == labels).sum().item()
            test_char_total += labels.numel()
            test_full_correct += (preds == labels).all(dim=1).sum().item()
            test_full_total += labels.size(0)
    
    test_char_acc = test_char_correct / test_char_total if test_char_total > 0 else 0.0
    test_full_acc = test_full_correct / test_full_total if test_full_total > 0 else 0.0
    
    print(f"Тестовая точность (символьная): {test_char_acc:.4f} ({test_char_correct}/{test_char_total})")
    print(f"Тестовая точность (полная):     {test_full_acc:.4f} ({test_full_correct}/{test_full_total})")
    print(f"Лучшая валидационная точность:  {best_full_acc:.4f}")
    print("="*60)
    
    # ========== СОХРАНЯЕМ ТЕСТОВЫЕ РЕЗУЛЬТАТЫ В ОТДЕЛЬНЫЙ ФАЙЛ ==========
    with open("test_results.txt", "w", encoding="utf-8") as f:
        f.write("="*50 + "\n")
        f.write("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ\n")
        f.write("="*50 + "\n\n")
        f.write(f"Тестовая символьная точность (test_char_acc): {test_char_acc:.4f}\n")
        f.write(f"Тестовая полная точность (test_full_acc):     {test_full_acc:.4f}\n")
        f.write(f"Лучшая валидационная полная точность:        {best_full_acc:.4f}\n")
        f.write("="*50 + "\n")
    
    # ========== ТАКЖЕ ДОБАВЛЯЕМ ТЕСТОВЫЕ ЗНАЧЕНИЯ В CSV ==========
    with open("training_results.csv", "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([])  # пустая строка для разделения
        writer.writerow(["TEST_RESULTS", "", "", ""])
        writer.writerow(["test_char_acc", test_char_acc, "", ""])
        writer.writerow(["test_full_acc", test_full_acc, "", ""])
        writer.writerow(["best_val_full_acc", best_full_acc, "", ""])
    
    print("\n✅ Все результаты сохранены:")
    print("   - training_results.csv (200 эпох + тестовые результаты)")
    print("   - test_results.txt (краткий отчет)")
    
    # ========== РИСУЕМ ГРАФИКИ ==========
    plt.figure(figsize=(12, 5))
    
    # График 1: Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs_list, train_losses, 'b-', linewidth=1)
    plt.xlabel('Эпоха')
    plt.ylabel('Loss')
    plt.title('Функция потерь')
    plt.grid(True, alpha=0.3)
    
    # График 2: Точность
    plt.subplot(1, 2, 2)
    plt.plot(epochs_list, val_char_accs, 'g-', linewidth=1, label='Символьная точность (val)')
    plt.plot(epochs_list, val_full_accs, 'r-', linewidth=1, label='Полная точность (val)')
    plt.axhline(y=test_char_acc, color='orange', linestyle='--', label=f'Тест (символьная) = {test_char_acc:.3f}')
    plt.axhline(y=test_full_acc, color='purple', linestyle=':', label=f'Тест (полная) = {test_full_acc:.3f}')
    plt.xlabel('Эпоха')
    plt.ylabel('Точность')
    plt.title('Точность распознавания')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150)
    plt.show()
    
    print("\n✅ Графики сохранены в 'training_curves.png'")


if __name__ == "__main__":
    train_real()