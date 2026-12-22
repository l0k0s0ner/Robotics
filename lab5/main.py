
import cv2
import numpy as np
from pathlib import Path

folder = Path(__file__).parent
results = folder.parent / "results"
results.mkdir(exist_ok=True)

# Загрузка параметров камеры из лабораторной №4
calibration = np.load(
    folder.parent / "lab4" / "calibration.npz"
)

camera_matrix = calibration["camera_matrix"]
dist_coeffs = calibration["dist_coeffs"]
image_size = tuple(calibration["image_size"])

# Размер маркера в метрах
marker_size = 0.096

# Координаты углов маркера в пространстве
half = marker_size / 2

object_points = np.array([
    [-half, half, 0],
    [half, half, 0],
    [half, -half, 0],
    [-half, -half, 0]
], dtype=np.float32)

# Настройка детектора ArUco
aruco_dict = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_250
)

parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

# Загрузка фотографий
photos = sorted((folder / "photos").glob("*.jpg"))

errors = []

for photo in photos:
    image = cv2.imread(str(photo))

    if image is None:
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Приведение ориентации к фотографиям калибровки
    if image.shape[1::-1] == image_size[::-1]:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Проверка разрешения
    if gray.shape[::-1] != image_size:
        print(photo.name, "- другое разрешение")
        continue

    # Обнаружение маркеров
    corners, ids, rejected = detector.detectMarkers(gray)

    if ids is None or 0 not in ids:
        print(photo.name, "- маркер не найден")
        continue

    index = np.where(ids.flatten() == 0)[0][0]

    # Определение положения маркера
    success, rvec, tvec = cv2.solvePnP(
        object_points,
        corners[index].reshape(4, 2),
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE
    )

    if not success:
        print(photo.name, "- ошибка определения положения")
        continue

    # Вычисление расстояния до центра маркера
    distance = np.linalg.norm(tvec)

    # Реальное расстояние из названия файла
    real_distance = float(photo.stem) / 100

    # Вычисление погрешности
    error = abs(distance - real_distance)
    percent = error / real_distance * 100
    errors.append(error)

    print(f"\nФотография: {photo.name}")
    print(f"Расчетное расстояние: {distance:.4f} м")
    print(f"Реальное расстояние: {real_distance:.4f} м")
    print(f"Абсолютная погрешность: {error * 100:.2f} см")
    print(f"Относительная погрешность: {percent:.2f}%")

    # Отображение границ маркера и осей координат
    cv2.aruco.drawDetectedMarkers(image, corners, ids)

    cv2.drawFrameAxes(
        image, camera_matrix, dist_coeffs,
        rvec, tvec, marker_size / 2
    )

    # Отображение вычисленного расстояния
    cv2.putText(
        image, f"Distance: {distance:.3f} m",
        (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 255, 0), 2
    )

    # Сохранение обработанной фотографии
    cv2.imwrite(
        str(results / f"lab5_{photo.name}"), image
    )

print(f"\nУспешно обработано: {len(errors)} из {len(photos)}")

if errors:
    print(f"Средняя абсолютная погрешность: "
          f"{np.mean(errors) * 100:.2f} см")
