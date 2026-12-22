
import cv2
import numpy as np
from pathlib import Path

# Открытие видеофайла
folder = Path(__file__).parent
(folder.parent / "results").mkdir(exist_ok=True)
cap = cv2.VideoCapture(str(folder / "catball.mp4"))

# Получение параметров исходного видео
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Создание файла для сохранения обработанного видео
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    str(folder.parent / "results" / "lab2_video.mp4"),
    fourcc, fps, (width, height)
)

# Диапазон желтого цвета в HSV
lower = np.array([20, 100, 100])
upper = np.array([40, 255, 255])

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    # Перевод изображения в HSV и создание маски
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

    if contours:
        contour = max(contours, key=cv2.contourArea)

        # Игнорирование слишком маленьких объектов
        if cv2.contourArea(contour) > 500:
            cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)

            # Вычисление центра масс контура
            moments = cv2.moments(contour)

            if moments["m00"] != 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])

                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                text = f"Center: ({cx}, {cy})"

    # Вывод координат или сообщения об отсутствии объекта
    cv2.putText(frame, text, (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0), 2)

    # Сохранение обработанного кадра в видео
    out.write(frame)

    cv2.imshow("Ball detection", frame)

    key = cv2.waitKey(33) & 0xFF

    # Сохранение кадра по нажатию S
    if key == ord("s"):
        cv2.imwrite(str(folder.parent / "results" / "lab2_video.png"), frame)

    # Выход по нажатию Q
    if key == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
