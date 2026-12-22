
import cv2
import numpy as np
from pathlib import Path

folder = Path(__file__).parent
results = folder.parent / "results"
results.mkdir(exist_ok=True)

# Количество внутренних углов и размер клетки в сантиметрах
chessboard_size = (9, 6)
square_size = 2.4

# Координаты углов шахматной доски в пространстве
objp = np.zeros((9 * 6, 3), np.float32)
objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)
objp *= square_size

object_points = []
image_points = []
image_size = None

# Загрузка фотографий
photos = sorted((folder / "photos").glob("*.jpg"))

# Критерий уточнения координат углов
criteria = (cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

for photo in photos:
    image = cv2.imread(str(photo))

    if image is None:
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if image_size is None:
        image_size = gray.shape[::-1]

    if gray.shape[::-1] != image_size:
        print(photo.name, "- другое разрешение")
        continue

    # Поиск внутренних углов
    ret, corners = cv2.findChessboardCorners(
        gray, chessboard_size
    )

    if ret:
        # Уточнение координат углов
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), criteria
        )

        object_points.append(objp)
        image_points.append(corners)

        # Отображение найденных углов
        cv2.drawChessboardCorners(
            image, chessboard_size, corners, ret
        )

        cv2.imwrite(
            str(results / f"lab4_{photo.name}"), image
        )

        print(photo.name, "- углы найдены")
    else:
        print(photo.name, "- углы не найдены")

print(f"\nУспешно обработано: {len(image_points)} из {len(photos)}")

if len(image_points) < 10:
    print("Недостаточно фотографий для калибровки")
else:
    # Калибровка камеры
    error, camera_matrix, dist_coeffs, rvecs, tvecs = (
        cv2.calibrateCamera(
            object_points, image_points,
            image_size, None, None
        )
    )

    print("\nМатрица камеры:")
    print(camera_matrix)

    print("\nФокусные расстояния:")
    print(f"fx = {camera_matrix[0, 0]:.2f} пикселей")
    print(f"fy = {camera_matrix[1, 1]:.2f} пикселей")

    print("\nКоэффициенты искажения:")
    print(dist_coeffs)

    print(f"\nОшибка репроекции: {error:.4f} пикселей")

    # Сохранение параметров для лабораторной №5
    np.savez(
        folder / "calibration.npz",
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_size=image_size
    )

    print("\nПараметры камеры сохранены!")
