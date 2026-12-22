
import cv2
import numpy as np
from pathlib import Path

folder = Path(__file__).parent
(folder.parent / "results").mkdir(exist_ok=True)

# Подключение веб-камеры    
cap = cv2.VideoCapture(0)

# Диапазон черного цвета в HSV
lower = np.array([0, 0, 0])
upper = np.array([179, 255, 80])

# Номер сохраняемого кадра
photo_number = 1

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    # Создание цветовой маски
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)

    # Удаление мелких помех
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Поиск внешних контуров
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    text = "Object not found"
    suitable_contours = []

    # Отбор контуров по площади и пропорциям
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)

        if 1000 < area < 20000 and 1.5 < h / w < 4:
            suitable_contours.append(contour)

    if suitable_contours:
        contour = max(suitable_contours, key=cv2.contourArea)

        # Отображение контура термокружки
        cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)

        # Вычисление центра масс
        moments = cv2.moments(contour)

        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])

            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            text = f"Center: ({cx}, {cy})"

    # Вывод координат
    cv2.putText(frame, text, (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0), 2)

    cv2.imshow("Mug detection", frame)

    key = cv2.waitKey(1) & 0xFF

    # Сохранение кадров для отчета
    if key == ord("s"):
        cv2.imwrite(
            str(folder.parent / "results" /
                f"lab2_camera_{photo_number}.png"), frame
        )
        photo_number += 1

    # Завершение программы
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
