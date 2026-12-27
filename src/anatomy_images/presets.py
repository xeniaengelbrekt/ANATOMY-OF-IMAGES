"""Research-oriented, editable starter configurations for image analysis.

Presets group existing feature keys by analytical question. They are not
professional standards, validated batteries, or psychological measures.
"""

PRESETS = {
    "Общий профиль": {
        "id": "general_profile",
        "purpose": "Получить компактное описание основных формальных характеристик изображения.",
        "tasks": [
            "Первично изучить отдельное изображение",
            "Описать и осмотреть небольшой корпус",
            "Выбрать направление для более подробного анализа",
        ],
        "metric_keys": [
            "width_original", "height_original", "aspect_ratio",
            "r_mean", "g_mean", "b_mean", "s_mean", "v_mean",
            "colorfulness_hasler", "gray_entropy",
            "glcm_contrast", "edge_density_canny", "laplacian_variance",
        ],
        "families": ["Геометрия", "Цвет", "Распределение яркости", "Текстура", "Границы и детализация"],
        "note": "Обзорный профиль, а не исчерпывающий анализ и не оценка качества или эстетической ценности.",
    },
    "Цвет и тон": {
        "id": "colour_tone",
        "purpose": "Изучить цветовые и тональные характеристики и их распределение.",
        "tasks": [
            "Сопоставить цветовые профили изображений",
            "Исследовать распределение каналов и насыщенности",
            "Проверить тональные различия между группами",
        ],
        "metric_keys": [
            "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
            "r_entropy", "g_entropy", "b_entropy",
            "hue_circular_mean", "hue_circular_concentration",
            "s_mean", "s_std", "v_mean", "v_std",
            "colorfulness_hasler", "gray_entropy",
            "spatial_mean_luminance_mean_2x2", "spatial_mean_luminance_std_2x2",
            "spatial_mean_luminance_mean_4x4", "spatial_mean_luminance_std_4x4",
        ],
        "families": ["Цвет", "Распределение яркости", "Пространственная организация"],
        "note": "HSV V не является калиброванной фотометрической яркостью. RGB и HSV не перцептивно равномерны. CIELAB и RMS-контраст по L* пока не реализованы.",
    },
    "Текстура и детализация": {
        "id": "texture_detail",
        "purpose": "Описать локальные изменения, текстурные свойства и структуру границ.",
        "tasks": [
            "Сравнить текстурные характеристики изображений",
            "Исследовать локальный контраст и плотность границ",
            "Проверить чувствительность структуры к масштабу",
        ],
        "metric_keys": [
            "gray_entropy",
            "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity",
            "glcm_energy", "glcm_correlation",
            "edge_density_canny", "laplacian_variance",
            "edge_density_scale_64", "edge_density_scale_128", "edge_density_scale_256",
        ],
        "families": ["Распределение яркости", "Текстура", "Границы и детализация"],
        "note": "GLCM зависит от квантования, расстояний и направлений. Canny и дисперсия Лапласиана не являются прямыми мерами внимания, семантической детализации или универсального качества.",
    },
    "Пространственная организация": {
        "id": "spatial_organization",
        "purpose": "Посмотреть, как яркость, локальный контраст и границы распределены по областям изображения.",
        "tasks": [
            "Сопоставить пространственные профили изображений",
            "Изучить неоднородность распределения характеристик",
            "Описать зеркальные различия и центр–периферию",
        ],
        "metric_keys": [
            "grid_luminance_entropy_4x4",
            "horizontal_mirror_difference", "vertical_mirror_difference",
            "spatial_edge_density_mean_2x2", "spatial_edge_density_std_2x2",
            "spatial_edge_density_mean_4x4", "spatial_edge_density_std_4x4",
            "spatial_local_contrast_mean_2x2", "spatial_local_contrast_std_2x2",
            "spatial_local_contrast_mean_4x4", "spatial_local_contrast_std_4x4",
            "spatial_mean_luminance_mean_2x2", "spatial_mean_luminance_std_2x2",
            "spatial_mean_luminance_mean_4x4", "spatial_mean_luminance_std_4x4",
            "center_luminance_mean", "periphery_luminance_mean",
            "center_periphery_luminance_difference",
        ],
        "families": ["Пространственная организация", "Границы и детализация"],
        "note": "Геометрический центр не является центром внимания. Сеточные показатели зависят от кадрирования и размера сетки; зеркальное различие не исчерпывает композиционную симметрию.",
    },
}

CORPUS_AUDIT = {
    "id": "corpus_audit",
    "title": "Аудит корпуса",
    "purpose": "Проверить техническую однородность набора до сравнения изображений.",
    "checks": [
        "Разрешение и соотношение сторон",
        "Точные дубликаты SHA-256",
        "Кандидаты в близкие дубликаты dHash (требуют ручной проверки)",
        "Неоднородные настройки обработки",
        "Происхождение и обработка цветовых профилей",
    ],
    "note": "Аудит выявляет потенциальные технические различия, но не подтверждает психологическую или экспериментальную эквивалентность стимулов.",
}


def metric_family(metric_name: str) -> str:
    name = metric_name.lower()
    if name.startswith(("width_", "height_", "pixel_count", "aspect_ratio")):
        return "Геометрия"
    if name.startswith(("rgb_", "r_", "g_", "b_", "hue_", "s_", "colorfulness")):
        return "Цвет"
    if name in {"gray_entropy"} or name.startswith("v_"):
        return "Распределение яркости"
    if name.startswith("glcm_"):
        return "Текстура"
    if name.startswith(("edge_", "laplacian_")):
        return "Границы и детализация"
    if name.startswith(("spatial_", "grid_", "horizontal_", "vertical_", "center_", "periphery_")):
        return "Пространственная организация"
    return "Прочие показатели"


METRIC_EXPLANATIONS = {
    "aspect_ratio": ("Соотношение сторон", "Отношение ширины исходного изображения к высоте. Описывает геометрию кадра, а не композиционный баланс."),
    "gray_entropy": ("Энтропия яркости", "Энтропия Шеннона гистограммы сигнала, полученного текущим преобразованием RGB в серый. Зависит от квантования и числа бинов; не равна субъективной сложности или неопределённости."),
    "edge_density_canny": ("Плотность границ Canny", "Доля пикселей, отнесённых алгоритмом Canny к границам при заданных параметрах. Не является картой внимания или значимости объектов."),
    "laplacian_variance": ("Дисперсия лапласиана", "Дисперсия отклика оператора Лапласа. Может быть чувствительна к резкости, но зависит от содержания, масштаба и шума."),
    "glcm_contrast": ("GLCM contrast", "Контраст матрицы совместной встречаемости уровней серого. Зависит от расстояния, угла и квантования."),
    "glcm_homogeneity": ("GLCM homogeneity", "Однородность матрицы совместной встречаемости. Это математическое описание локальных пар уровней серого, а не человеческое впечатление однородности."),
    "hue_circular_mean": ("Круговое среднее оттенка", "Среднее направление оттенка на цветовом круге с весом по насыщенности. Для почти ахроматических изображений значение не определено."),
    "colorfulness_hasler": ("Цветность Hasler–Süsstrunk", "Показатель цветности на основе статистики оппонентных цветовых различий. Не является оценкой привлекательности или предпочтения."),
    "grid_luminance_entropy_4x4": ("Пространственная энтропия яркости 4×4", "Энтропия распределения средних значений яркости по ячейкам сетки 4×4. Зависит от кадрирования и выбранной сетки."),
    "horizontal_mirror_difference": ("Горизонтальное зеркальное различие", "Средняя абсолютная разница между изображением и его горизонтальным отражением. Ноль означает точную зеркальную симметрию по этой оси."),
    "vertical_mirror_difference": ("Вертикальное зеркальное различие", "Средняя абсолютная разница между изображением и его вертикальным отражением. Не описывает все возможные формы композиционной симметрии."),
}
