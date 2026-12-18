
import numpy as np
from PIL import Image
from pathlib import Path

# Папка для сохранения результатов
OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(exist_ok=True)


# Сохранение изображения
def save_image(image, name):
    image = np.clip(image, 0, 255).astype(np.uint8)
    Image.fromarray(image).save(OUT_DIR / name)


# Отображение изображения
def show_image(image, title):
    image = np.clip(image, 0, 255).astype(np.uint8)
    Image.fromarray(image).show(title=title)


# Создание исходного изображения с вертикальными белыми полосами
def create_bars_image():
    height = 210
    width = 240

    image = np.zeros((height, width), dtype=np.uint8)

    bar_width = 7
    gap = 17

    for i in range(10):
        x = i * (bar_width + gap) + 10
        image[:, x:x + bar_width] = 255

    return image


# Получение окна изображения
def get_window(image, y, x, size):
    radius = size // 2

    padded = np.pad(
        image,
        radius,
        mode="edge"
    )

    return padded[
        y:y + size,
        x:x + size
    ]


# 5.1. Арифметическое среднее
def arithmetic_mean_filter(image, size):
    result = np.zeros_like(image, dtype=float)

    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            window = get_window(image, y, x, size)
            result[y, x] = np.mean(window)

    return result


# 5.2. Медианный фильтр
def median_filter(image, size):
    result = np.zeros_like(image, dtype=float)

    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            window = get_window(image, y, x, size)
            result[y, x] = np.median(window)

    return result


# 5.3. Геометрическое среднее
def geometric_mean_filter(image, size):
    result = np.zeros_like(image, dtype=float)
    eps = 1e-10

    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            window = get_window(image, y, x, size)
            window = np.maximum(window, eps)

            result[y, x] = np.exp(np.mean(np.log(window)))

    return result


# 5.4. Гармоническое среднее
def harmonic_mean_filter(image, size):
    result = np.zeros_like(image, dtype=float)
    eps = 1e-10

    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            window = get_window(image, y, x, size)

            result[y, x] = len(window.flatten()) / np.sum(
                1.0 / np.maximum(window, eps)
            )

    return result


# 5.5 и 5.6. Контрагармоническое среднее
def contraharmonic_filter(image, size, Q):
    result = np.zeros_like(image, dtype=float)
    eps = 1e-10

    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            window = get_window(image, y, x, size).astype(float)

            if Q < 0 and np.any(window == 0):
                result[y, x] = 0
                continue

            numerator = np.sum(window ** (Q + 1))
            denominator = np.sum(window ** Q)

            if denominator == 0:
                result[y, x] = 0
            else:
                result[y, x] = numerator / denominator

    return result


# 5.7. Фильтр максимума
def max_filter(image, size):
    result = np.zeros_like(image, dtype=float)

    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            window = get_window(image, y, x, size)
            result[y, x] = np.max(window)

    return result


# 5.8. Усечённое среднее
def alpha_trimmed_mean_filter(image, size, d=2):
    result = np.zeros_like(image, dtype=float)

    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            window = get_window(image, y, x, size)
            values = np.sort(window.flatten())

            if d >= len(values):
                result[y, x] = np.mean(values)
            else:
                trimmed = values[d // 2:len(values) - d // 2]

                if len(trimmed) == 0:
                    result[y, x] = np.mean(values)
                else:
                    result[y, x] = np.mean(trimmed)

    return result


# 5.9. Фильтр средней точки
def midpoint_filter(image, size):
    result = np.zeros_like(image, dtype=float)

    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            window = get_window(image, y, x, size)

            result[y, x] = (
                np.max(window) + np.min(window)
            ) / 2

    return result


# 5.11. Добавление импульсного шума
def add_salt_pepper_noise(image, probability=0.03, seed=42):
    rng = np.random.default_rng(seed)

    result = image.copy()

    random_values = rng.random(image.shape)

    result[random_values < probability / 2] = 0
    result[
        (random_values >= probability / 2) &
        (random_values < probability)
    ] = 255

    return result


# Основная программа
def main():
    print("Creating source image...")

    original = create_bars_image()

    save_image(original, "original.png")
    show_image(original, "Original image")

    # 5.1. Арифметическое среднее 3x3
    result = arithmetic_mean_filter(original, 3)
    save_image(result, "task_5_1.png")

    # 5.2. Арифметическое среднее 7x7
    result = arithmetic_mean_filter(original, 7)
    save_image(result, "task_5_2.png")

    # 5.3. Медианный фильтр 9x9
    result = median_filter(original, 9)
    save_image(result, "task_5_3.png")

    # 5.4. Геометрическое среднее 3x3
    result = geometric_mean_filter(original, 3)
    save_image(result, "task_5_4.png")

    # 5.5. Гармоническое среднее 3x3
    result = harmonic_mean_filter(original, 3)
    save_image(result, "task_5_5.png")

    # 5.6. Контрагармоническое среднее Q = 1.5
    result = contraharmonic_filter(original, 3, 1.5)
    save_image(result, "task_5_6.png")

    # 5.7. Контрагармоническое среднее Q = -1.5
    result = contraharmonic_filter(original, 3, -1.5)
    save_image(result, "task_5_7.png")

    # 5.8. Усечённое среднее
    result = alpha_trimmed_mean_filter(original, 3, d=2)
    save_image(result, "task_5_8.png")

    # 5.9. Фильтр средней точки
    result = midpoint_filter(original, 3)
    save_image(result, "task_5_9.png")

    # 5.10. Сравнение фильтров
    filters = [
        ("Arithmetic mean", arithmetic_mean_filter(original, 3)),
        ("Median", median_filter(original, 3)),
        ("Geometric mean", geometric_mean_filter(original, 3)),
        ("Harmonic mean", harmonic_mean_filter(original, 3)),
        ("Midpoint", midpoint_filter(original, 3))
    ]

    for name, filtered in filters:
        filename = name.lower().replace(" ", "_")
        save_image(filtered, f"task_5_10_{filename}.png")

    # 5.11. Контрагармоническое среднее при импульсном шуме
    constant_image = np.full((100, 100), 120, dtype=np.uint8)

    noisy_image = add_salt_pepper_noise(
        constant_image,
        probability=0.03
    )

    save_image(noisy_image, "task_5_11_noisy.png")

    # Q > 0 подавляет чёрные импульсы (pepper)
    pepper_result = contraharmonic_filter(
        noisy_image, 3, 1.5
    )

    save_image(
        pepper_result,
        "task_5_11_Q_positive.png"
    )

    # Q < 0 подавляет белые импульсы (salt)
    salt_result = contraharmonic_filter(
        noisy_image, 3, -1.5
    )

    save_image(
        salt_result,
        "task_5_11_Q_negative.png"
    )

    print("All tasks completed!")
    print("Images saved in:", OUT_DIR)

    # Показываем основные результаты
    show_image(pepper_result, "Q = 1.5")
    show_image(salt_result, "Q = -1.5")



