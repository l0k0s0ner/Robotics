
import cv2
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

folder = Path(__file__).parent
(folder.parent / "results").mkdir(exist_ok=True)
# Загрузка каскадов Хаара
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
)

smile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_smile.xml"
)

# Шрифт для отображения русского текста
font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 24)

# Подключение камеры
cap = cv2.VideoCapture(0)

# Переменные для расчета FPS
start_time = time.time()
previous_time = start_time
frame_count = 0
photo_number = 1

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Обнаружение лиц
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5,
        minSize=(100, 100)
    )

    messages = []

    for (x, y, w, h) in faces:

        # Рамка вокруг лица
        cv2.rectangle(frame, (x, y),
                      (x + w, y + h), (255, 0, 0), 2)

        # Верхняя часть лица для поиска глаз
        eye_region = gray[y:y + h // 2, x:x + w]

        eyes = eye_cascade.detectMultiScale(
            eye_region, scaleFactor=1.1,
            minNeighbors=5, minSize=(20, 20)
        )

        # Рамки вокруг глаз
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(
                frame, (x + ex, y + ey),
                (x + ex + ew, y + ey + eh),
                (0, 255, 0), 2
            )

        # Нижняя часть лица для поиска улыбки
        smile_region = gray[y + h // 2:y + h, x:x + w]

        smiles = smile_cascade.detectMultiScale(
            smile_region, scaleFactor=1.7,
            minNeighbors=20
        )

        # Рамки вокруг улыбки
        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(
                frame, (x + sx, y + h // 2 + sy),
                (x + sx + sw, y + h // 2 + sy + sh),
                (0, 0, 255), 2
            )

        # Проверка глаз и улыбки
        if len(eyes) < 2:
            messages.append("Открой глаза")

        if len(smiles) == 0:
            messages.append("Улыбнись")

    # Отображение сообщений на русском языке
    if messages:
        image = Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        draw = ImageDraw.Draw(image)

        for i, message in enumerate(messages):
            draw.text(
                (15, 50 + i * 30), message,
                font=font, fill=(255, 0, 0)
            )

        frame = cv2.cvtColor(
            np.array(image), cv2.COLOR_RGB2BGR
        )

    # Расчет текущего FPS
    current_time = time.time()
    time_difference = current_time - previous_time

    fps = 1 / time_difference if time_difference > 0 else 0

    previous_time = current_time
    frame_count += 1

    cv2.putText(frame, f"FPS: {fps:.1f}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0), 2)

    cv2.imshow("Face detection", frame)

    key = cv2.waitKey(1) & 0xFF

    # Сохранение кадров для отчета
    if key == ord("s"):
        cv2.imwrite(
            str(folder.parent / "results" /
                f"lab3_{photo_number}.png"), frame
        )
        photo_number += 1

    if key == ord("q"):
        break

# Расчет среднего FPS за время работы программы
total_time = time.time() - start_time

if total_time > 0:
    average_fps = frame_count / total_time
    print(f"Средний FPS: {average_fps:.2f}")

cap.release()
cv2.destroyAllWindows()
