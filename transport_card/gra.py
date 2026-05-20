import pandas as pd
import matplotlib.pyplot as plt

# Загружаем данные
# df = pd.read_csv("D:/runs/detect/detector_training/card_detector/results.csv")
df = pd.read_excel("D:/runs/detect/detector_training/card_detector/results.xlsx")

# Создаём 4 графика (2×2)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Динамика обучения детектора карт', fontsize=14)

# 1. Train Loss
axes[0, 0].plot(df['epoch'], df['train/box_loss'] + df['train/cls_loss'], 'b-', marker='o', linewidth=2)
axes[0, 0].set_xlabel('Эпоха')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Функция потерь (Train)')
axes[0, 0].grid(True, alpha=0.3)

# 2. mAP50 и mAP50-95
axes[0, 1].plot(df['epoch'], df['metrics/mAP50(B)'], 'purple', marker='o', linewidth=2, label='mAP50')
axes[0, 1].plot(df['epoch'], df['metrics/mAP50-95(B)'], 'orange', marker='s', linewidth=2, label='mAP50-95')
axes[0, 1].set_xlabel('Эпоха')
axes[0, 1].set_ylabel('mAP')
axes[0, 1].set_title('Точность детекции')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Precision
axes[1, 0].plot(df['epoch'], df['metrics/precision(B)'], 'green', marker='o', linewidth=2)
axes[1, 0].set_xlabel('Эпоха')
axes[1, 0].set_ylabel('Precision')
axes[1, 0].set_title('Точность (Precision)')
axes[1, 0].set_ylim(0.8, 1.0)
axes[1, 0].grid(True, alpha=0.3)

# 4. Recall
axes[1, 1].plot(df['epoch'], df['metrics/recall(B)'], 'red', marker='o', linewidth=2)
axes[1, 1].set_xlabel('Эпоха')
axes[1, 1].set_ylabel('Recall')
axes[1, 1].set_title('Полнота (Recall)')
axes[1, 1].set_ylim(0.8, 1.0)
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('detector_training/card_detector/training_curves.png', dpi=150)
plt.show()

print("✅ Графики сохранены в 'detector_training/card_detector/training_curves.png'")