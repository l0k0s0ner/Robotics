
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Загрузка исходного изображения
folder = Path(__file__).parent
(folder.parent / "results").mkdir(exist_ok=True)
image = cv2.imread(str(folder / "image.jpeg"))

# 1. Размытие по Гауссу
blurred = cv2.GaussianBlur(image, (9, 9), 0)

# 2. Повышение резкости с помощью свертки
kernel = np.array([[0, -1, 0],
                   [-1, 5, -1],
                   [0, -1, 0]])

sharpened1 = cv2.filter2D(image, -1, kernel)

# 3. Повышение резкости методом маски нерезкости
sharpened2 = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

# 4. Выделение границ оператором Собеля
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

edges = cv2.magnitude(sobel_x, sobel_y)
edges = cv2.convertScaleAbs(edges)
edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

# 5. Комбинирование результатов
combined = cv2.addWeighted(blurred, 0.5, edges, 0.5, 0)
combined = cv2.addWeighted(combined, 0.4, sharpened2, 0.6, 0)

# 6. Отображение результатов
images = [
    image,
    blurred,
    sharpened1,
    sharpened2,
    edges,
    combined
]

titles = [
    "Исходное изображение",
    "Размытие по Гауссу",
    "Резкость: свертка",
    "Резкость: маска нерезкости",
    "Выделение границ",
    "Комбинация изображений"
]

plt.figure(figsize=(15, 9))

for i in range(len(images)):
    plt.subplot(2, 3, i + 1)
    plt.title(titles[i])
    plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
    plt.axis("off")

plt.tight_layout()

# Сохранение результатов для отчета
plt.savefig(folder.parent / "results" / "lab1.png", dpi=200)

plt.show()
