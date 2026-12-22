
import cv2
import numpy as np
from pathlib import Path

folder = Path(__file__).parent

# Размер клетки в пикселях
square = 100
cols = 10
rows = 7

# Создание шахматной доски
board = np.full((rows * square, cols * square), 255, dtype=np.uint8)

for y in range(rows):
    for x in range(cols):
        if (x + y) % 2 == 0:
            board[y * square:(y + 1) * square,
                  x * square:(x + 1) * square] = 0

# Добавление белой рамки
chessboard = cv2.copyMakeBorder(
    board, 50, 50, 50, 50,
    cv2.BORDER_CONSTANT, value=255
)

cv2.imwrite(str(folder / "chessboard.png"), chessboard)

# Словарь ArUco из примера преподавателя
aruco_dict = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_250
)

# Создание отдельного маркера с ID 0
marker = cv2.aruco.generateImageMarker(aruco_dict, 0, 600)

marker = cv2.copyMakeBorder(
    marker, 100, 100, 100, 100,
    cv2.BORDER_CONSTANT, value=255
)

cv2.imwrite(str(folder / "aruco.png"), marker)

# Шахматная доска с четырьмя маркерами
combined = np.full((900, 1500), 255, dtype=np.uint8)

combined[100:800, 250:1250] = board

positions = [(50, 50), (1300, 50),
             (50, 700), (1300, 700)]

for marker_id, (x, y) in enumerate(positions):
    marker = cv2.aruco.generateImageMarker(
        aruco_dict, marker_id, 150
    )
    combined[y:y + 150, x:x + 150] = marker

cv2.imwrite(
    str(folder / "chessboard_aruco.png"), combined
)

print("Все шаблоны успешно созданы!")
