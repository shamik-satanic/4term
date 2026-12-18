# =========================
# ЗАДАНИЕ 5.11
# =========================

def create_noisy_image(value, noise_type, probability=0.03):
    img = np.full((100, 100), value, dtype=np.float64)

    rng = np.random.default_rng(42)
    mask = rng.random(img.shape) < probability

    if noise_type == "pepper":
        img[mask] = 0

    elif noise_type == "salt":
        img[mask] = 255

    return img


def contra_filter(img, size, q):
    w = windows(img, size)

    eps = 1e-10
    values = np.maximum(w, eps)

    numerator = np.sum(values ** (q + 1), axis=(-2, -1))
    denominator = np.sum(values ** q, axis=(-2, -1))

    result = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0
    )

    return result


# Создаём изображения с чёрным и белым импульсным шумом.
pepper_image = create_noisy_image(120, "pepper")
salt_image = create_noisy_image(120, "salt")

save_image("5_11_original_pepper", pepper_image)
save_image("5_11_original_salt", salt_image)

# (а) Q > 0 — удаление чёрного шума.
result_a = contra_filter(pepper_image, 3, 1.5)
save_image("5_11_a_remove_black_Q_1_5", result_a)

# (б) Q < 0 — удаление белого шума.
result_b = contra_filter(salt_image, 3, -1.5)
save_image("5_11_b_remove_white_Q_minus_1_5", result_b)

# (в) Неправильный знак параметра Q.
# Положительный Q для белого шума.
result_c1 = contra_filter(salt_image, 3, 1.5)
save_image("5_11_c_wrong_sign_salt", result_c1)

# Отрицательный Q для чёрного шума.
result_c2 = contra_filter(pepper_image, 3, -1.5)
save_image("5_11_c_wrong_sign_pepper", result_c2)

# (г) Исследование фильтра при Q = -1.5.
result_d1 = contra_filter(pepper_image, 3, -1.5)
result_d2 = contra_filter(salt_image, 3, -1.5)

save_image("5_11_d_Q_minus_1_5_pepper", result_d1)
save_image("5_11_d_Q_minus_1_5_salt", result_d2)

# (д) Исследование областей постоянной яркости.
for brightness in (50, 100, 150, 200):
    constant_image = np.full((100, 100), brightness, dtype=np.float64)

    positive = contra_filter(constant_image, 3, 1.5)
    negative = contra_filter(constant_image, 3, -1.5)

    save_image(f"5_11_e_constant_{brightness}_Q_plus",
               positive)

    save_image(f"5_11_e_constant_{brightness}_Q_minus",
               negative)

    print(
        f"Яркость {brightness}: "
        f"Q=1.5 -> {positive[50, 50]:.2f}; "
        f"Q=-1.5 -> {negative[50, 50]:.2f}"
    )

print("Задание 5.11 выполнено.")