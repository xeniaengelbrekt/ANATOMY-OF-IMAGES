from __future__ import annotations

import json
from datetime import datetime, timezone
import sys

import PIL
import scipy
import skimage
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageChops, ImageOps, features

from anatomy_images import __version__
from anatomy_images.engine import (
    DEFAULT_MAX_SIDE,
    analyze_image_bytes,
    analyze_pil_image,
    diagnostic_maps,
    transform_image,
)
from anatomy_images.presets import METRIC_EXPLANATIONS, PRESETS, metric_family
from anatomy_images.quality import audit_corpus
from anatomy_images.metric_passports import (
    FEATURE_PIPELINE_VERSION,
    PASSPORT_VERSION,
    METRIC_PASSPORTS,
    REFERENCES,
    get_metric_passport,
)
from anatomy_images.validation import run_synthetic_reference_checks
from anatomy_images.statistics import compare_independent_groups, holm_adjust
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

from anatomy_images.sensitivity import (
    SENSITIVITY_FEATURES,
    build_sensitivity_reference_set,
    run_sensitivity_analysis,
)

st.set_page_config(
    page_title="ANATOMY OF IMAGES",
    page_icon="◫",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      html, body, [class*="css"] { font-family: 'Aptos', 'Segoe UI', sans-serif; }
      section[data-testid="stSidebar"] { display: none; }\n      button[data-testid="collapsedControl"] { display: none; }\n      .block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; }
      h1, h2, h3 { letter-spacing: -0.035em; }
      .brand-kicker { font-family: 'Consolas', monospace; font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; opacity: .7; }
      .hero-title { font-size: clamp(2.4rem, 5vw, 4.5rem); font-weight: 800; line-height: .98; letter-spacing: -.065em; margin: .35rem 0 1rem 0; }
      .hero-copy { font-size: 1.05rem; max-width: 760px; line-height: 1.7; opacity: .82; }
      .quiet-card { border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 1rem 1.15rem; min-height: 130px; }
      .metric-note { font-size: .88rem; line-height: 1.55; opacity: .78; }
      .mono { font-family: 'Consolas', monospace; }
      div[data-testid="stMetric"] { border: 1px solid rgba(128,128,128,.2); padding: 12px 14px; border-radius: 12px; }
      .footer-note { font-size: .78rem; opacity: .62; border-top: 1px solid rgba(128,128,128,.2); padding-top: 1rem; margin-top: 2.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "records" not in st.session_state:
    st.session_state.records = []
if "last_import_summary" not in st.session_state:
    st.session_state.last_import_summary = None


@st.cache_data(show_spinner=False)
def cached_sensitivity_payload(reference_id: str) -> tuple[pd.DataFrame, dict[str, int], str]:
    references = build_sensitivity_reference_set()
    result = run_sensitivity_analysis(references[reference_id]["image"])
    return result["results"], result["summary"], result["method_note"]


def current_records() -> list[dict[str, Any]]:
    return list(st.session_state.records)


def records_frame(records: list[dict[str, Any]] | None = None) -> pd.DataFrame:
    rows = []
    for record in records if records is not None else current_records():
        profile = record.get("color_profile") or {}
        row = {
            "image_id": record["image_id"],
            "filename": record["filename"],
            "group": record["group"],
            "sha256": record["sha256"],
            "duplicate_of": record.get("duplicate_of", ""),
            "color_management_status": profile.get("status", "unknown"),
            "source_profile_name": profile.get("source_profile_name", ""),
            "source_color_space": profile.get("source_color_space", ""),
            "profile_sha256": profile.get("profile_sha256", ""),
        }
        row.update(record["features"])
        rows.append(row)
    return pd.DataFrame(rows)


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"image_id", "filename", "group", "sha256", "duplicate_of", "difference_hash"}
    return [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]


def family_for_columns(columns: list[str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for column in columns:
        result.setdefault(metric_family(column), []).append(column)
    return result


def metric_label(key: str) -> str:
    if key in METRIC_EXPLANATIONS:
        return METRIC_EXPLANATIONS[key][0]
    return key.replace("_", " ").capitalize()


BEGINNER_EXPLANATIONS = {
    "aspect_ratio": "Показывает форму кадра: насколько изображение шире, чем выше, или наоборот. Это помогает заметить, что изображения имеют разные пропорции.",
    "r_mean": "Среднее значение красного канала во всех пикселях. Чем оно выше, тем больше в цифровых данных вклад красного канала; это не оценка того, насколько изображение кажется красным человеку.",
    "g_mean": "Среднее значение зелёного канала во всех пикселях. Описывает цифровой канал, а не субъективное впечатление о цвете.",
    "b_mean": "Среднее значение синего канала во всех пикселях. Описывает цифровой канал, а не субъективное впечатление о цвете.",
    "s_mean": "Средняя насыщенность в модели HSV. Низкие значения чаще соответствуют приглушённым или близким к серому цветам, высокие — более насыщенным. Это техническая характеристика цветового представления.",
    "v_mean": "Среднее значение V в модели HSV. Оно связано с максимальным RGB-каналом каждого пикселя, но не равно измеренной светлоте или яркости в физическом смысле.",
    "colorfulness_hasler": "Оценивает, насколько сильно различаются цветовые каналы и насколько велик их общий разброс. Это один числовой показатель цветности, а не оценка красоты или гармоничности палитры.",
    "gray_entropy": "Показывает, насколько равномерно распределены значения серого по гистограмме. Низкое значение означает, что многие пиксели попадают в небольшое число тональных интервалов; высокое — что распределение более разнообразно. Пространственное расположение пикселей здесь не учитывается.",
    "glcm_contrast": "Описывает, насколько часто соседние пиксели заметно различаются по уровню серого. Большие значения указывают на более выраженные локальные перепады в масштабе, заданном алгоритмом.",
    "glcm_homogeneity": "Описывает, насколько часто соседние пиксели имеют близкие уровни серого. Большие значения соответствуют более похожим соседним значениям при выбранных настройках.",
    "edge_density_canny": "Показывает долю изображения, которую алгоритм выделил как границы — места резкого изменения тона. Это не число объектов и не карта того, куда смотрит человек.",
    "laplacian_variance": "Показывает разброс резких локальных изменений яркости. Иногда он выше у более детализированных или резких изображений, но шум и мелкая текстура тоже могут его увеличивать.",
    "horizontal_mirror_difference": "Сравнивает изображение с его отражением слева направо. Небольшое значение означает, что две половины похожи после отражения; большое — что различаются. Это только один способ описать симметрию.",
    "vertical_mirror_difference": "Сравнивает изображение с отражением сверху вниз. Небольшое значение означает большее сходство при таком отражении; большое — больше различий.",
    "grid_luminance_entropy_4x4": "Сначала изображение делится на 16 участков, затем сравниваются средние уровни серого в этих участках. Показатель описывает, насколько неодинаково участки распределены по тону.",
    "center_luminance_mean": "Среднее значение серого сигнала в центральной эллиптической области изображения. Это геометрический центр кадра, а не предполагаемый центр внимания.",
    "periphery_luminance_mean": "Среднее значение серого сигнала за пределами центральной эллиптической области. Помогает описать различие между центром и краями кадра.",
    "center_periphery_luminance_difference": "Разница среднего серого сигнала между центральной областью и периферией. Положительное значение означает, что центр светлее по используемому цифровому сигналу; отрицательное — темнее.",
}

def metric_description(key: str) -> str:
    if key in METRIC_EXPLANATIONS:
        return METRIC_EXPLANATIONS[key][1]
    family = metric_family(key)
    generic = {
        "Геометрия": "Технические размеры исходного изображения или его соотношение сторон.",
        "Цвет": "Описательная статистика каналов и цветовых характеристик в выбранном цветовом представлении.",
        "Распределение яркости": "Статистическое описание распределения интенсивности пикселей; не субъективная оценка светлоты.",
        "Текстура": "Показатель матрицы совместной встречаемости уровней серого; зависит от параметров расчёта.",
        "Границы и детализация": "Алгоритмическое описание границ или отклика фильтра; не показатель внимания.",
        "Пространственная организация": "Сводное описание распределения характеристик по фиксированным областям изображения.",
    }
    return generic.get(family, "Числовой дескриптор изображения. См. методологические ограничения в документации.")


def render_metric_passport(passport: dict[str, Any]) -> None:
    st.caption(f"{passport['passport_id']} · паспорт {passport['passport_version']} · конвейер {FEATURE_PIPELINE_VERSION}")
    st.markdown("**Операционализируемое свойство**")
    st.write(passport["property"])
    st.markdown("**Определение и формула**")
    st.write(passport["definition"])
    st.code(passport["formula"])
    st.markdown("**Параметры реализации**")
    st.write(passport["parameters"])
    st.markdown("**Предобработка**")
    st.write(passport["preprocessing"])
    st.markdown("**Единицы и ожидаемый диапазон**")
    st.write(f"{passport['units']} Диапазон: {passport['expected_range']}")
    st.markdown("**Чувствительность**")
    for item in passport["sensitivities"]:
        st.markdown(f"- {item}")
    st.markdown("**Границы интерпретации**")
    for item in passport["interpretation_limits"]:
        st.markdown(f"- {item}")
    if passport["references"]:
        st.markdown("**Источники**")
        for reference_id in passport["references"]:
            reference = REFERENCES[reference_id]
            st.markdown(f"- [{reference_id}]({reference['url']}) — {reference['citation']}")
            st.caption(reference["role"])
    st.warning(passport["validation_status"])


def show_empty_state() -> None:
    st.info("Пока нет загруженных изображений. Перейдите в раздел **Загрузить изображения**, чтобы начать.")


def navigate_to(page_name: str) -> None:
    """Update sidebar navigation from a button callback before widgets render."""
    st.session_state["page_nav"] = page_name


def start_preset(preset_name: str) -> None:
    st.session_state["active_preset"] = preset_name
    st.session_state["page_nav"] = "Рабочее пространство"


def render_header(section: str, subtitle: str) -> None:
    st.markdown(f'<div class="brand-kicker">ANATOMY OF IMAGES / {section}</div>', unsafe_allow_html=True)
    st.title(section)
    st.caption(subtitle)


page = st.session_state.get("page_nav", "Главная")

if page == "Главная":
    st.markdown('<div class="brand-kicker">A visual research & learning environment</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">ANATOMY<br>OF IMAGES</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">Исследовательская среда для измерения и изучения формальных характеристик цифровых изображений. Начните с вопроса, на который хотите ответить.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.subheader("Что вы хотите исследовать?")
    preset_cards = [
        ("01", "Общий профиль", "Начните отсюда, если пока не знаете, что именно хотите измерить. Получите обзор цвета, тонов, текстуры и пропорций.", "Для первого знакомства с изображением"),
        ("02", "Цвет и тон", "Разберитесь, какие цвета и тональные значения присутствуют в изображении и как они распределены.", "Для изучения палитры и светлых/тёмных областей"),
        ("03", "Текстура и детализация", "Посмотрите на узоры, мелкие перепады, резкие границы и локальную неоднородность.", "Для изучения поверхности и структуры"),
        ("04", "Пространственная организация", "Узнайте, как характеристики меняются от участка к участку, в центре и по краям.", "Для изучения распределения внутри кадра"),
    ]
    for row_start in (0, 2):
        cols = st.columns(2)
        for col, item in zip(cols, preset_cards[row_start:row_start + 2]):
            number, title, description, examples = item
            with col:
                with st.container(border=True):
                    st.markdown(f'<div class="brand-kicker">{number} / ANALYSIS PROFILE</div>', unsafe_allow_html=True)
                    st.subheader(title)
                    st.write(description)
                    st.caption(examples)
                    if st.button(
                        "Начать анализ",
                        key=f"home_preset_{number}",
                        use_container_width=True,
                        on_click=start_preset,
                        args=(title,),
                    ):
                        pass
    st.divider()
    with st.container(border=True):
        st.markdown("**Нужен собственный набор показателей?**")
        st.write("Можно собрать анализ вручную в справочнике методов — с объяснениями и ограничениями каждого показателя.")
        st.button(
            "Открыть справочник методов",
            key="home_custom",
            use_container_width=True,
            on_click=navigate_to,
            args=("Библиотека методов",),
        )
    st.info("Все профили — редактируемые стартовые конфигурации. Показатели описывают цифровые файлы и сами по себе не измеряют красоту, эмоции, внимание или психологические реакции.")
    if current_records():
        df = records_frame()
        st.subheader("Текущая сессия")
        a, b, c = st.columns(3)
        a.metric("Изображений", len(df))
        b.metric("Пользовательских групп", df["group"].nunique())
        c.metric("Точных дубликатов", int(df["duplicate_of"].fillna("").astype(str).ne("").sum()))
        st.dataframe(df[["image_id", "filename", "group", "duplicate_of"]], use_container_width=True, hide_index=True)


elif page == "Рабочее пространство":
    preset_names = list(PRESETS)
    active_name = st.session_state.get("active_preset", preset_names[0])
    if active_name not in PRESETS:
        active_name = preset_names[0]
    preset = PRESETS[active_name]
    st.markdown('<div class="brand-kicker">ANATOMY OF IMAGES / ANALYSIS WORKSPACE</div>', unsafe_allow_html=True)
    st.title(active_name)
    st.caption(preset["purpose"])
    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.write("Загрузите изображение или набор изображений. Мы покажем не только числа, но и объясним, что именно они описывают.")
    with top_right:
        st.button("← Все направления", on_click=navigate_to, args=("Главная",), use_container_width=True)

    with st.container(border=True):
        st.markdown("**Что вы узнаете в этом анализе**")
        st.write(preset["beginner_intro"])
        for question in preset["questions"]:
            st.markdown(f"- {question}")
        st.markdown("**Что появится в результатах**")
        for output in preset["outputs"]:
            st.markdown(f"- {output}")
        st.caption("Показатели описывают свойства цифрового файла. Они не оценивают красоту, эмоции, внимание или качество изображения.")
    chosen_metrics = list(preset["metric_keys"])
    with st.expander("Настроить показатели (для тех, кто хочет изменить стандартный набор)"):
        chosen_metrics = st.multiselect(
            "Что включить в результаты",
            options=preset["metric_keys"],
            default=preset["metric_keys"],
            format_func=lambda key: f"{metric_label(key)} · {key}",
            key=f"workspace_metrics_{preset['id']}",
            help="Можно убрать отдельные показатели. По умолчанию выбран весь набор профиля.",
        )
        st.write(preset["note"])
        st.button("Открыть справочник методов", on_click=navigate_to, args=("Библиотека методов",), key="workspace_open_library")

    st.subheader("1. Какой анализ вы хотите провести?")
    analysis_modes = {
        "Одно изображение": "Подробно разобрать одно изображение и объяснить каждый показатель.",
        "Группа изображений": "Описать корпус: диапазоны, типичные значения и разброс.",
        "Сравнить изображения": "Сопоставить два или более изображения по выбранным характеристикам.",
        "Сравнить группы": "Сопоставить две или более группы; статистический вывод зависит от дизайна исследования.",
    }
    analysis_mode = st.radio("Тип анализа", list(analysis_modes), key=f"analysis_mode_{preset['id']}")
    st.write(analysis_modes[analysis_mode])
    if analysis_mode == "Одно изображение":
        st.caption("Выберите ровно один файл.")
    elif analysis_mode == "Группа изображений":
        st.caption("До 30 файлов за загрузку, до 150 МБ суммарно и до 20 МБ на файл.")
    elif analysis_mode == "Сравнить изображения":
        st.caption("Нужно не менее двух файлов. Сравнение отдельных изображений будет описательным.")
    else:
        st.caption("Загрузите изображения с разными названиями групп. Не смешивайте парные и независимые наблюдения.")
    st.subheader("2. Изображения")
    uploads = st.file_uploader(
        "Добавить изображения",
        type=["jpg", "jpeg", "png", "webp", "tif", "tiff", "bmp"],
        accept_multiple_files=True,
        key=f"workspace_upload_{preset['id']}",
    )
    upload_group = st.text_input("Название группы (необязательно)", value="Без группы", key=f"workspace_group_{preset['id']}")
    max_side = st.select_slider(
        "Максимальная сторона для расчёта",
        options=[600, 800, 1000, 1200, 1600],
        value=DEFAULT_MAX_SIDE,
        key=f"workspace_max_side_{preset['id']}",
        help="Изображения уменьшаются пропорционально, без изменения соотношения сторон.",
    )
    invalid_uploads = bool(uploads and (len(uploads) > 30 or sum(item.size for item in uploads) > 150 * 1024 * 1024))
    if invalid_uploads:
        st.error("Ограничение загрузки: не более 30 файлов и 150 МБ за один пакет.")
    if analysis_mode == "Одно изображение" and uploads and len(uploads) != 1:
        st.warning("Для этого режима выберите ровно одно изображение.")
    if analysis_mode == "Сравнить изображения" and uploads and len(uploads) < 2:
        st.warning("Для сравнения нужно не менее двух изображений.")
    if st.button("Загрузить и рассчитать показатели", type="primary", disabled=not uploads or invalid_uploads or (analysis_mode == "Одно изображение" and len(uploads) != 1) or (analysis_mode == "Сравнить изображения" and len(uploads) < 2)):
        added, errors = 0, []
        existing_hashes = {item["sha256"]: item["image_id"] for item in current_records()}
        for upload in uploads:
            if upload.size > 20 * 1024 * 1024:
                errors.append(f"{upload.name}: файл больше 20 МБ")
                continue
            try:
                result = analyze_image_bytes(upload.getvalue(), max_side=int(max_side))
                digest = result["sha256"]
                image_id = f"IMG_{digest[:10].upper()}"
                if any(item["image_id"] == image_id for item in current_records()):
                    image_id = f"{image_id}_{len(current_records()) + 1:02d}"
                preview_buffer = BytesIO()
                result["preview"].save(preview_buffer, format="PNG")
                st.session_state.records.append({
                    "image_id": image_id,
                    "filename": upload.name,
                    "group": upload_group.strip() or "Без группы",
                    "sha256": digest,
                    "duplicate_of": existing_hashes.get(digest, ""),
                    "features": result["features"],
                    "preview_png": preview_buffer.getvalue(),
                    "original_size": result["original_size"],
                    "processed_size": result["processed_size"],
                    "max_side": int(max_side),
                    "color_profile": result["color_profile"],
                })
                existing_hashes.setdefault(digest, image_id)
                added += 1
            except Exception as exc:
                errors.append(f"{upload.name}: {type(exc).__name__}: {exc}")
        st.session_state["workspace_last_upload"] = {"added": added, "errors": errors, "preset": active_name}
    last_upload = st.session_state.get("workspace_last_upload")
    if last_upload and last_upload.get("preset") == active_name:
        if last_upload["added"]:
            st.success(f"Добавлено изображений: {last_upload['added']}")
        if last_upload["errors"]:
            st.warning("\n".join(last_upload["errors"]))

    records = current_records()
    if records and analysis_mode == "Сравнить группы":
        st.subheader("Назначить изображения в группы")
        st.write("Проверьте метку группы у каждого файла. Изображения одной группы должны соответствовать одному и тому же условию или набору.")
        for record in records:
            current_group = record.get("group", "Без группы")
            new_group = st.text_input(
                f"Группа для «{record['filename']}»",
                value=current_group,
                key=f"assign_group_{record['image_id']}",
            )
            if new_group != current_group:
                record["group"] = new_group.strip() or "Без группы"
    if records:
        st.divider()
        st.subheader("3. Результаты выбранного анализа")
        df_all = records_frame()
        available_metrics = [key for key in chosen_metrics if key in df_all.columns]
        if not available_metrics:
            st.warning("Выберите хотя бы один показатель, доступный в результатах.")
        else:
            view = df_all[["image_id", "filename", "group"] + available_metrics].copy()
            if analysis_mode == "Сравнить изображения":
                st.subheader("Сравнение изображений")
                options = {f"{row.filename} · {row.image_id}": row.image_id for row in df_all.itertuples()}
                selected = st.multiselect("Выберите два или более изображения", list(options), default=list(options)[:min(2, len(options))], key=f"compare_images_{preset['id']}")
                selected_ids = [options[label] for label in selected]
                chosen = df_all[df_all["image_id"].isin(selected_ids)]
                if len(chosen) >= 2:
                    st.markdown("**Визуальное сопоставление**")
                    visual_records = [next(item for item in records if item["image_id"] == image_id) for image_id in selected_ids]
                    visual_cols = st.columns(min(len(visual_records), 3))
                    for col, visual_record in zip(visual_cols, visual_records[:3]):
                        with col:
                            st.image(visual_record["preview_png"], caption=visual_record["filename"], use_container_width=True)
                    if len(visual_records) == 2:
                        first_image = Image.open(BytesIO(visual_records[0]["preview_png"])).convert("RGB")
                        second_image = Image.open(BytesIO(visual_records[1]["preview_png"])).convert("RGB")
                        common_size = (max(first_image.width, second_image.width), max(first_image.height, second_image.height))
                        aligned_first = Image.new("RGB", common_size, "white")
                        aligned_second = Image.new("RGB", common_size, "white")
                        first_copy, second_copy = first_image.copy(), second_image.copy()
                        first_copy.thumbnail(common_size, Image.Resampling.LANCZOS)
                        second_copy.thumbnail(common_size, Image.Resampling.LANCZOS)
                        aligned_first.paste(first_copy, ((common_size[0]-first_copy.width)//2, (common_size[1]-first_copy.height)//2))
                        aligned_second.paste(second_copy, ((common_size[0]-second_copy.width)//2, (common_size[1]-second_copy.height)//2))
                        difference = ImageChops.difference(aligned_first, aligned_second)
                        with st.expander("Показать карту попиксельных различий"):
                            st.image(difference, caption="Абсолютная разница RGB после вписывания изображений в общий холст", use_container_width=True)
                            st.caption("Светлые области показывают места с большими различиями кодовых значений RGB. Это не карта смысловых различий и не перцептивная мера. Сопоставление имеет прямой смысл только при одинаковом кадрировании, масштабе и выравнивании; белые поля могут возникнуть из-за разных пропорций.")
                    st.dataframe(chosen[["filename"] + available_metrics], use_container_width=True, hide_index=True)
                    st.markdown("**Как отличаются выбранные изображения**")
                    for metric in available_metrics:
                        vals = pd.to_numeric(chosen[metric], errors="coerce").dropna()
                        if len(vals) < 2:
                            continue
                        delta = float(vals.iloc[1] - vals.iloc[0])
                        relation = "выше" if delta > 0 else "ниже" if delta < 0 else "такое же"
                        st.write(f"**{metric_label(metric)}:** у «{chosen.iloc[1]['filename']}» значение {relation}, чем у «{chosen.iloc[0]['filename']}», на {abs(delta):.4g}.")
                        with st.expander("Что именно измеряет этот показатель и как понимать разницу"):
                            st.write(BEGINNER_EXPLANATIONS.get(metric, metric_description(metric)))
                            passport = get_metric_passport(metric)
                            if passport:
                                st.markdown(f"**Операциональное определение:** {passport['definition']}")
                                st.markdown(f"**Единицы и диапазон:** {passport['units']} · {passport['expected_range']}")
                                st.markdown(f"**На что чувствителен:** {'; '.join(passport['sensitivities'])}")
                                st.markdown(f"**Ограничения:** {'; '.join(passport['interpretation_limits'])}")
                else:
                    st.info("Выберите не менее двух изображений.")
            elif analysis_mode == "Сравнить группы":
                st.subheader("Сравнение групп")
                names = sorted(df_all["group"].dropna().astype(str).unique())
                if len(names) >= 2:
                    group_a = st.selectbox("Первая группа", names, key=f"compare_group_a_{preset['id']}")
                    group_b = st.selectbox("Вторая группа", [name for name in names if name != group_a], key=f"compare_group_b_{preset['id']}")
                    a, b = df_all[df_all["group"] == group_a], df_all[df_all["group"] == group_b]
                    st.write(f"В группе «{group_a}» — {len(a)} изображений; в группе «{group_b}» — {len(b)}.")
                    rows = []
                    for metric in available_metrics:
                        av = pd.to_numeric(a[metric], errors="coerce").dropna()
                        bv = pd.to_numeric(b[metric], errors="coerce").dropna()
                        if len(av) and len(bv):
                            rows.append({"Показатель": metric_label(metric), "Среднее A": av.mean(), "Среднее B": bv.mean(), "Разница B − A": bv.mean()-av.mean(), "Медиана A": av.median(), "Медиана B": bv.median(), "n A": len(av), "n B": len(bv)})
                    if rows:
                        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                        st.markdown("**Статистическое сравнение**")
                        st.write("По умолчанию показывается только описательная сводка. Тесты ниже применимы, только если каждое изображение — отдельная независимая единица наблюдения. Если несколько изображений получены от одного участника, из одной серии, источника или одного исходного стимула, независимость может нарушаться.")
                        design = st.radio(
                            "Как устроены наблюдения?",
                            ["Только описательная сводка", "Две независимые группы изображений"],
                            key=f"stats_design_{preset['id']}",
                            help="Парные измерения пока не поддерживаются: для них нужен отдельный идентификатор пары и проверка структуры данных.",
                        )
                        if design == "Две независимые группы изображений":
                            confirmed = st.checkbox(
                                "Подтверждаю: каждое изображение является независимой единицей наблюдения; группы сформированы независимо.",
                                key=f"stats_independence_{preset['id']}",
                            )
                            if not confirmed:
                                st.info("Подтвердите структуру данных или оставьте описательную сводку. Приложение не может определить независимость изображений по пикселям и именам файлов.")
                            else:
                                test_rows = []
                                skipped = []
                                for metric in available_metrics:
                                    try:
                                        result = compare_independent_groups(a[metric], b[metric])
                                        test_rows.append({"key": metric, **result})
                                    except ValueError as exc:
                                        skipped.append(f"{metric_label(metric)}: {exc}")
                                if test_rows:
                                    welch_adjusted = holm_adjust([row["welch_p"] for row in test_rows])
                                    mw_adjusted = holm_adjust([row["mann_whitney_p"] for row in test_rows])
                                    display_rows = []
                                    for index, result in enumerate(test_rows):
                                        diff = result["mean_difference_b_minus_a"]
                                        hedges = result["hedges_g"]
                                        display_rows.append({
                                            "Показатель": metric_label(result["key"]),
                                            "n A / n B": f"{result['n_a']} / {result['n_b']}",
                                            "Разница средних B − A": f"{diff:.4g}",
                                            "95% ДИ разницы": f"[{result['ci_low']:.4g}; {result['ci_high']:.4g}]",
                                            "Hedges' g": "не определён" if hedges is None else f"{hedges:.4g}",
                                            "Welch p": f"{result['welch_p']:.4g}",
                                            "Welch p (Holm)": f"{welch_adjusted[index]:.4g}",
                                            "Mann–Whitney p": f"{result['mann_whitney_p']:.4g}",
                                            "M–W p (Holm)": f"{mw_adjusted[index]:.4g}",
                                        })
                                    st.dataframe(pd.DataFrame(display_rows), use_container_width=True, hide_index=True)
                                    if any(min(row["n_a"], row["n_b"]) < 5 for row in test_rows):
                                        st.warning("В одной или обеих группах есть менее пяти изображений. Оценки и p-значения при таком объёме данных могут быть нестабильны; не трактуйте результат как надёжное подтверждение гипотезы.")
                                    st.caption("Welch: сравнение средних, разница B − A и 95% доверительный интервал. Hedges' g — стандартизованная разница средних с поправкой на малую выборку. Mann–Whitney — ранговый тест различий распределений, а не универсальный тест медиан. Поправка Holm применяется отдельно к семейству тестов каждой процедуры по выбранным показателям.")
                                    st.warning("Эти тесты не исправляют псевдорепликацию и смещения выборки. Если изображения вложены в участников, сессии, авторов или серии, сначала агрегируйте данные на корректном уровне либо используйте модель, учитывающую такую структуру. Для парного дизайна эти результаты неприменимы.")
                                else:
                                    st.info("Недостаточно валидных наблюдений для расчёта тестов: в каждой группе нужно не менее двух конечных значений показателя.")
                                for message in skipped:
                                    st.caption("Пропущено — " + message)
                        else:
                            st.caption("Статистические тесты не выполняются. Средние, медианы и разницы выше описывают только загруженные файлы.");
                    st.warning("Важно: пиксели одного изображения не являются независимыми наблюдениями. Сравнение изображений не автоматически эквивалентно сравнению участников или экспериментальных единиц.")
                else:
                    st.info("Для сравнения нужны минимум две разные метки групп. Добавьте изображения с разными названиями групп.")
            else:
                st.subheader("Что показывают измерения")
            if analysis_mode == "Одно изображение" and len(records) == 1:
                record = records[0]
                preview = Image.open(BytesIO(record["preview_png"])).convert("RGB")
                rgb = np.asarray(preview, dtype=np.float32) / 255.0
                maps = diagnostic_maps(rgb)
                st.image(record["preview_png"], caption=record["filename"], use_container_width=True)
                st.markdown("**Как читать это изображение**")
                st.write("Ниже — диагностические представления, построенные из пикселей. Они помогают увидеть, какие особенности учитывают некоторые алгоритмы; это не карты внимания человека.")
                map_cols = st.columns(len(maps))
                for map_col, (map_name, map_array) in zip(map_cols, maps.items()):
                    with map_col:
                        st.image(map_array, caption=map_name, clamp=True, use_container_width=True)
                st.subheader("Показатели простыми словами")
                for metric in available_metrics:
                    value = pd.to_numeric(pd.Series([df_all.iloc[0][metric]]), errors="coerce").iloc[0]
                    if pd.isna(value):
                        value_text = "не определено для этого изображения"
                    else:
                        value_text = f"{value:.4g}"
                    passport = get_metric_passport(metric)
                    with st.container(border=True):
                        st.markdown(f"**{metric_label(metric)}**")
                        st.markdown(f"**Получено:** {value_text}")
                        st.write(BEGINNER_EXPLANATIONS.get(metric, metric_description(metric)))
                        if passport:
                            st.caption(f"Что измеряется: {passport['property']}")
                            st.caption(f"Как понимать: {passport['definition']}")
                            if passport["interpretation_limits"]:
                                st.caption("Важно: " + " ".join(passport["interpretation_limits"]))
            elif analysis_mode == "Группа изображений":
                st.dataframe(view, use_container_width=True, hide_index=True)
                st.subheader("Распределения по набору изображений")
                st.write("Здесь графики показывают, как значения показателя распределены между загруженными изображениями. Для одного изображения такие графики не строятся.")
                for metric in available_metrics:
                    values = pd.to_numeric(df_all[metric], errors="coerce").dropna()
                    if values.empty:
                        continue
                    with st.expander(metric_label(metric), expanded=False):
                        st.write(metric_description(metric))
                        histogram = pd.DataFrame({metric_label(metric): values.to_numpy()})
                        st.bar_chart(histogram)
                        st.caption(f"n = {len(values)} · среднее {values.mean():.4g} · медиана {values.median():.4g} · диапазон {values.min():.4g}–{values.max():.4g}")
            csv_data = view.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Скачать результаты этого профиля (CSV)",
                csv_data,
                file_name=f"anatomy_of_images_{preset['id']}_results.csv",
                mime="text/csv",
            )
            st.caption("В текущей версии вычислительное ядро рассчитывает полный набор признаков при импорте; рабочее пространство показывает и экспортирует только показатели выбранного профиля. Вычисление только выбранных признаков будет отдельной оптимизацией.")
    else:
        st.info("После загрузки изображения здесь появятся таблица показателей, описательные сводки и графики.")


elif page == "Загрузить изображения":
    render_header("Загрузить изображения", "Добавьте изображения в текущую сессию. Заполнять метаданные заранее не нужно.")
    st.markdown("Поддерживаются JPG, JPEG, PNG, WEBP, TIFF и BMP. Встроенные ICC-профили преобразуются в sRGB; для файлов без профиля предполагается sRGB, а CMYK без ICC не принимается. Ограничения демо-версии: 20 МБ на файл, до 30 файлов и 150 МБ за одну загрузку, 40 млн пикселей после декодирования.")
    uploads = st.file_uploader(
        "Выберите изображения",
        type=["jpg", "jpeg", "png", "webp", "tif", "tiff", "bmp"],
        accept_multiple_files=True,
        key="image_uploads",
    )
    group_label = st.text_input("Группа (необязательно)", placeholder="Например: фотографии природы, рекламные макеты, Dreamcore")
    max_side = st.select_slider("Максимальная сторона для расчёта", options=[600, 800, 1000, 1200, 1600], value=DEFAULT_MAX_SIDE, help="Большие изображения пропорционально уменьшаются перед расчётом. Исходный размер сохраняется в метаданных.")
    if uploads and len(uploads) > 30:
        st.error("За одну загрузку можно добавить не более 30 файлов. Разделите корпус на несколько пакетов.")
    elif uploads and sum(upload.size for upload in uploads) > 150 * 1024 * 1024:
        st.error("Общий размер выбранных файлов превышает 150 МБ. Разделите корпус на несколько пакетов.")
    if st.button("Добавить и проанализировать", type="primary", disabled=not uploads or len(uploads) > 30 or sum(upload.size for upload in uploads) > 150 * 1024 * 1024):
        added, errors, skipped_size = 0, [], 0
        existing_hashes = {r["sha256"]: r["image_id"] for r in current_records()}
        counters: dict[str, int] = {}
        for upload in uploads:
            raw = upload.getvalue()
            if len(raw) > 20 * 1024 * 1024:
                skipped_size += 1
                errors.append(f"{upload.name}: файл больше 20 МБ")
                continue
            try:
                result = analyze_image_bytes(raw, max_side=int(max_side))
                digest = result["sha256"]
                base_id = f"IMG_{digest[:10].upper()}"
                counters[base_id] = counters.get(base_id, 0) + 1
                image_id = base_id if counters[base_id] == 1 and base_id not in {r["image_id"] for r in current_records()} else f"{base_id}_{counters[base_id]:02d}"
                duplicate_of = existing_hashes.get(digest, "")
                if not duplicate_of:
                    existing_hashes[digest] = image_id
                preview_buffer = BytesIO()
                result["preview"].save(preview_buffer, format="PNG")
                record = {
                    "image_id": image_id,
                    "filename": upload.name,
                    "group": group_label.strip() or "Без группы",
                    "sha256": digest,
                    "duplicate_of": duplicate_of,
                    "features": result["features"],
                    "preview_png": preview_buffer.getvalue(),
                    "original_size": result["original_size"],
                    "processed_size": result["processed_size"],
                    "max_side": int(max_side),
                    "color_profile": result["color_profile"],
                }
                st.session_state.records.append(record)
                added += 1
            except Exception as exc:
                errors.append(f"{upload.name}: {type(exc).__name__}: {exc}")
        st.session_state.last_import_summary = {"added": added, "errors": errors, "skipped_size": skipped_size}
    summary = st.session_state.last_import_summary
    if summary:
        if summary["added"]:
            st.success(f"Добавлено изображений: {summary['added']}")
        if summary["errors"]:
            st.warning("Некоторые файлы не обработаны:\n\n" + "\n".join(f"- {x}" for x in summary["errors"]))
    if current_records():
        st.subheader("Содержимое текущей сессии")
        df = records_frame()
        st.dataframe(df[["image_id", "filename", "group", "duplicate_of", "color_management_status", "width_original", "height_original"]], use_container_width=True, hide_index=True)
        if st.button("Очистить текущий проект"):
            st.session_state.records = []
            st.session_state.last_import_summary = None
            st.rerun()
    st.caption("Изображения хранятся только в оперативной памяти текущей сессии приложения. Постоянного хранилища и аккаунтов в этой версии нет. Не загружайте конфиденциальные или чувствительные изображения в публичную демонстрацию.")


elif page == "Изучить изображение":
    render_header("Изучить изображение", "Откройте изображение и рассмотрите его формальные характеристики по отдельности.")
    records = current_records()
    if not records:
        show_empty_state()
    else:
        labels = {f"{r['image_id']} · {r['filename']}": r for r in records}
        choice = st.selectbox("Изображение", list(labels))
        record = labels[choice]
        left, right = st.columns([1.05, 1])
        with left:
            st.image(record["preview_png"], use_container_width=True)
            st.caption(f"Исходный размер: {record['original_size'][0]} × {record['original_size'][1]} px · после подготовки: {record['processed_size'][0]} × {record['processed_size'][1]} px")
        with right:
            st.markdown(f"**ID:** {record['image_id']}")
            st.markdown(f"**Группа:** {record['group']}")
            st.markdown(f"**SHA-256:** {record['sha256'][:24]}…")
            profile = record.get("color_profile") or {}
            profile_labels = {
                "converted_embedded_icc_to_srgb": "Встроенный ICC преобразован в sRGB",
                "assumed_srgb_no_embedded_profile": "ICC отсутствует; принято предположение sRGB",
                "unknown": "Метаданные цветового профиля отсутствуют",
            }
            st.markdown(f"**Цветовое управление:** {profile_labels.get(profile.get('status', 'unknown'), profile.get('status', 'unknown'))}")
            if profile.get("source_profile_name"):
                st.caption(f"Исходный профиль: {profile['source_profile_name']} · {profile.get('source_color_space', '')}")

            for k, v in [("aspect_ratio", record["features"].get("aspect_ratio")), ("gray_entropy", record["features"].get("gray_entropy")), ("edge_density_canny", record["features"].get("edge_density_canny")), ("laplacian_variance", record["features"].get("laplacian_variance"))]:
                if v is not None and np.isfinite(v):
                    st.metric(metric_label(k), f"{v:.4f}")
        st.subheader("Диагностические карты")
        preview_rgb = np.asarray(Image.open(BytesIO(record["preview_png"])).convert("RGB"), dtype=np.float32) / 255.0
        maps = diagnostic_maps(preview_rgb)
        cols = st.columns(3)
        for col, (title, arr) in zip(cols, maps.items()):
            with col:
                st.image(arr, caption=title, clamp=True, use_container_width=True)
        st.subheader("Показатели по группам")
        df = pd.DataFrame([record["features"]])
        grouped = family_for_columns(numeric_feature_columns(df))
        tabs = st.tabs(list(grouped))
        for tab, (family, columns) in zip(tabs, grouped.items()):
            with tab:
                for key in columns:
                    value = record["features"].get(key)
                    if value is None or not np.isfinite(value):
                        continue
                    title, desc = METRIC_EXPLANATIONS.get(key, (metric_label(key), metric_description(key)))
                    with st.expander(f"{title} · {value:.5g}"):
                        st.write(desc)
                        st.caption(f"Техническое имя показателя: {key}")
                        passport = get_metric_passport(key)
                        if passport:
                            with st.expander("Открыть паспорт измерения"):
                                render_metric_passport(passport)


elif page == "Анализ корпуса":
    render_header("Анализ корпуса", "Обработайте все загруженные изображения и выберите прозрачную конфигурацию показателей.")
    records = current_records()
    if not records:
        show_empty_state()
    else:
        df = records_frame()
        preset_name = st.selectbox("Профиль анализа", list(PRESETS), index=0)
        preset = PRESETS[preset_name]
        st.write(preset["purpose"])
        st.caption(preset["note"])
        groups = family_for_columns(numeric_feature_columns(df))
        available_families = list(groups)
        default_families = [x for x in preset["families"] if x in available_families]
        chosen_families = st.multiselect("Группы показателей", available_families, default=default_families)
        chosen_metrics = [m for family in chosen_families for m in groups[family]]
        if chosen_metrics:
            display_cols = ["image_id", "filename", "group"] + chosen_metrics
            st.dataframe(df[display_cols], use_container_width=True, hide_index=True)
            st.download_button("Скачать таблицу признаков (CSV)", df.to_csv(index=False).encode("utf-8-sig"), file_name="anatomy_of_images_features.csv", mime="text/csv")
        else:
            st.warning("Выберите хотя бы одну группу показателей.")
        st.subheader("Технический аудит корпуса")
        st.caption("Проверки помогают заметить особенности выборки до интерпретации метрик. Они не исключают изображения автоматически и не являются универсальными критериями качества.")
        audit_controls = st.columns(3)
        with audit_controls[0]:
            min_short_side = st.slider(
                "Минимальная короткая сторона, px",
                min_value=64, max_value=1024, value=256, step=32,
                help="Порог для предварительной отметки изображений небольшого разрешения. Это не универсальный стандарт пригодности.",
            )
        with audit_controls[1]:
            ratio_bounds = st.slider(
                "Диапазон соотношения сторон",
                min_value=0.2, max_value=5.0, value=(0.5, 2.0), step=0.05,
                help="Изображения за пределами диапазона будут отмечены для визуальной проверки, но не удалены.",
            )
        with audit_controls[2]:
            dhash_threshold = st.slider(
                "Порог кандидатов dHash",
                min_value=0, max_value=16, value=4, step=1,
                help="Максимальное число различающихся битов 64-битного difference hash. Совпадение — только кандидат на сходство, не подтверждение дубликата.",
            )
        audit = audit_corpus(
            records,
            min_short_side=int(min_short_side),
            aspect_ratio_min=float(ratio_bounds[0]),
            aspect_ratio_max=float(ratio_bounds[1]),
            dhash_max_distance=int(dhash_threshold),
        )
        audit_summary = audit["summary"]
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Точные дубликаты", audit_summary["exact_duplicate_images"])
        q2.metric("Небольшое разрешение", audit_summary["low_resolution_candidates"])
        q3.metric("Необычные пропорции", audit_summary["aspect_ratio_candidates"])
        q4.metric("Пары-кандидаты dHash", audit_summary["near_duplicate_candidates"])
        audit_df = pd.DataFrame(audit["items"])
        flagged_df = audit_df[audit_df["review_notes"].fillna("").ne("")]
        if flagged_df.empty:
            st.success("По выбранным порогам отдельных замечаний к разрешению, пропорциям и точным дубликатам не найдено.")
        else:
            st.markdown("**Изображения для ручной проверки**")
            st.dataframe(
                flagged_df[["image_id", "filename", "group", "width_original", "height_original", "short_side_px", "aspect_ratio", "review_notes"]],
                use_container_width=True,
                hide_index=True,
            )
        st.download_button(
            "Скачать технический аудит (CSV)",
            audit_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="anatomy_of_images_corpus_audit.csv",
            mime="text/csv",
        )
        if audit["near_duplicate_candidates"]:
            st.markdown("**Возможные визуально близкие пары**")
            st.dataframe(pd.DataFrame(audit["near_duplicate_candidates"]), use_container_width=True, hide_index=True)
            st.caption("difference hash сравнивает упрощённые структуры яркости. Он может пропускать сходные изображения и отмечать несвязанные изображения; просмотрите пары вручную.")
        elif audit_summary["near_duplicate_scan_skipped"]:
            st.info("Автоматический поиск пар dHash пропущен: в корпусе больше 500 изображений. Это ограничение защищает интерфейс от слишком дорогого попарного перебора.")
        settings = audit_summary["max_side_settings"]
        if len(settings) > 1:
            st.warning(
                "В одной сессии использованы разные настройки максимальной стороны для предобработки: "
                + ", ".join(str(value) for value in settings)
                + ". Проверьте столбцы исходного и обработанного размера перед объединением результатов."
            )
        if audit_summary["resized_images"]:
            st.caption(f"Изображений, уменьшенных перед расчётом: {audit_summary['resized_images']} из {audit_summary['n_images']}.")
        st.info("Все пороги — настраиваемые ориентиры для скрининга. Необычная пропорция или небольшая сторона не означают, что изображение нужно исключить: решение зависит от исследовательского вопроса и протокола выборки.")

        st.subheader("Сводка корпуса")
        n1, n2, n3 = st.columns(3)
        n1.metric("Изображений", len(df))
        n2.metric("Групп", df["group"].nunique())
        n3.metric("Точных повторов", int(df["duplicate_of"].fillna("").astype(str).ne("").sum()))
        st.caption("Все изображения обрабатываются одинаковым вычислительным ядром. Пресет только выбирает набор уже определённых показателей и не меняет смысл их интерпретации.")


elif page == "Сравнить группы":
    render_header("Сравнить группы", "Сравните распределения выбранного показателя между группами, назначенными вами при импорте.")
    records = current_records()
    if not records:
        show_empty_state()
    else:
        df = records_frame()
        group_counts = df["group"].value_counts()
        st.dataframe(group_counts.rename("Количество изображений").rename_axis("Группа").reset_index(), use_container_width=True, hide_index=True)
        if df["group"].nunique() < 2:
            st.info("Для сравнения добавьте изображения ещё хотя бы одной группы. При загрузке укажите новое название группы.")
        else:
            metric = st.selectbox("Показатель для сравнения", numeric_feature_columns(df), format_func=metric_label)
            summary = df.groupby("group", dropna=False)[metric].agg(["count", "mean", "median", "std"]).reset_index()
            st.dataframe(summary, use_container_width=True, hide_index=True)
            st.bar_chart(summary.set_index("group")[["mean"]])
            st.caption(f"Показатель: {metric_label(metric)}")
            title, desc = METRIC_EXPLANATIONS.get(metric, (metric_label(metric), metric_description(metric)))
            st.markdown(f"**Что измеряется:** {desc}")
            st.warning("Это описательное сравнение наблюдаемых файлов. Различия не доказывают причинный эффект, культурную принадлежность или психологическую реакцию. Учитывайте способ отбора изображений, размеры групп, дубликаты и смешивающие факторы.")


elif page == "Эксперимент":
    render_header("Эксперимент", "Измените несколько свойств копии изображения и посмотрите, как меняются измеряемые показатели.")
    records = current_records()
    if not records:
        show_empty_state()
    else:
        labels = {f"{r['image_id']} · {r['filename']}": r for r in records}
        record = labels[st.selectbox("Исходное изображение", list(labels))]
        original = Image.open(BytesIO(record["preview_png"])).convert("RGB")
        a, b = st.columns(2)
        with a:
            brightness = st.slider("Яркость", 0.3, 1.8, 1.0, 0.05)
            contrast = st.slider("Контраст", 0.3, 1.8, 1.0, 0.05)
        with b:
            saturation = st.slider("Насыщенность", 0.0, 2.0, 1.0, 0.05)
            blur = st.slider("Радиус размытия", 0.0, 5.0, 0.0, 0.25)
        transformed = transform_image(original, brightness, contrast, saturation, blur)
        c1, c2 = st.columns(2)
        c1.image(original, caption="Исходное изображение", use_container_width=True)
        c2.image(transformed, caption="Преобразованная копия", use_container_width=True)
        before = record["features"]
        after = analyze_pil_image(transformed, record["original_size"])
        key_options = [k for k in numeric_feature_columns(pd.DataFrame([before])) if k in after and np.isfinite(before.get(k, np.nan)) and np.isfinite(after.get(k, np.nan))]
        selected = st.multiselect("Показатели для просмотра", key_options, default=[k for k in ["rgb_mean", "gray_entropy", "edge_density_canny", "laplacian_variance"] if k in key_options])
        if selected:
            change_rows = []
            for key in selected:
                old, new = float(before[key]), float(after[key])
                change_rows.append({"Показатель": metric_label(key), "Исходное": old, "После преобразования": new, "Изменение": new - old})
            st.dataframe(pd.DataFrame(change_rows), use_container_width=True, hide_index=True)
        st.caption("Все преобразования применяются к копии. Исходный загруженный файл в проекте не перезаписывается. Этот режим демонстрирует чувствительность показателей к изменениям изображения, но не оценивает психологический эффект преобразования.")


elif page == "Обучение":
    render_header("Разобраться в изображении", "Короткие объяснения того, какие свойства изображения можно измерять и где заканчивается интерпретация.")
    topics = [
        ("Цвет и цветовые модели", "RGB описывает цифровое представление цветовых каналов. HSV разделяет оттенок, насыщенность и значение яркости, но не является перцептивно равномерной моделью. CIELAB может быть полезен для перцептивно мотивированных цветовых расстояний; в текущей демо-версии основные цветовые статистики рассчитываются в RGB/HSV.", "Средние значения каналов описывают распределение чисел, а не гармоничность палитры или привлекательность."),
        ("Яркость и энтропия", "Гистограмма яркости показывает, как часто встречаются разные уровни интенсивности. Энтропия Шеннона суммирует неопределённость этого распределения при фиксированном квантовании.", "Энтропия пиксельной гистограммы не учитывает пространственное расположение пикселей и не равна субъективной сложности."),
        ("Текстура и GLCM", "Матрица совместной встречаемости уровней серого (GLCM) описывает, как часто пары уровней серого встречаются на заданном расстоянии и под заданным углом. Из неё можно получить контраст, однородность и другие показатели.", "Результат зависит от расстояния, углов, числа уровней серого, масштаба и предобработки."),
        ("Границы и детализация", "Детектор Canny выделяет локальные границы по градиентам яркости. Плотность границ — доля пикселей, классифицированных как границы.", "Граница не обязательно соответствует объекту, а плотность границ не является картой внимания или визуальной значимости."),
        ("Пространственная организация", "Сетка делит изображение на области и позволяет сравнивать среднюю яркость, локальный контраст или плотность границ между ними.", "Сеточные показатели зависят от кадрирования, пропорций и выбранного размера сетки; это не универсальная модель композиции."),
        ("Техническая резкость", "Дисперсия лапласиана описывает вариативность отклика второго производного фильтра и может реагировать на размытие и высокочастотные детали.", "Показатель зависит от содержания, шума и масштаба. Он не является калиброванной оценкой качества фотографии."),
    ]
    for title, body, limit in topics:
        with st.expander(title, expanded=False):
            st.write(body)
            st.info("Ограничение интерпретации: " + limit)
    st.subheader("Принцип работы")
    st.markdown("**Наблюдаемое свойство → операциональное определение → алгоритм → числовой результат → ограничения интерпретации.**")
    st.caption("Учебные заметки — краткие вводные объяснения. Перед научной публикацией сверяйте точные формулы и параметры с паспортами показателей и первоисточниками.")


elif page == "Контрольные образцы":
    render_header(
        "Контрольные образцы",
        "Синтетические изображения с заранее известными свойствами для демонстрации поведения показателей.",
    )
    st.info(
        "Все изображения на этой странице создаются программно. Они не загружаются извне, "
        "не добавляются в текущий корпус и не сохраняются в сессии как пользовательские данные."
    )
    validation = run_synthetic_reference_checks()
    summary = validation["summary"]
    total_col, passed_col, failed_col = st.columns(3)
    total_col.metric("Проверок", summary["total"])
    passed_col.metric("Пройдено", summary["passed"])
    failed_col.metric("Замечаний", summary["failed"])
    if summary["failed"] == 0:
        st.success("Все встроенные контрольные проверки пройдены.")
    else:
        st.warning("Некоторые контрольные проверки не совпали с ожидаемыми значениями. Это повод проверить реализацию и зависимости.")

    labels = [example["title"] for example in validation["examples"]]
    tabs = st.tabs(labels)
    for example, tab in zip(validation["examples"], tabs):
        with tab:
            image_col, details_col = st.columns([1, 1])
            with image_col:
                st.image(example["image"], caption=example["title"], use_container_width=True)
            with details_col:
                st.write(example["description"])
                case_checks = [
                    item for item in validation["checks"]
                    if item["case_id"] == example["id"]
                ]
                case_df = pd.DataFrame([
                    {
                        "Показатель": item["feature"],
                        "Ожидается": item["expected"],
                        "Получено": item["observed"],
                        "Результат": "Пройдено" if item["passed"] else "Проверить",
                    }
                    for item in case_checks
                ])
                st.dataframe(case_df, use_container_width=True, hide_index=True)

    st.subheader("Полный протокол проверки")
    protocol_df = pd.DataFrame([
        {
            "Контрольный образец": item["case"],
            "Показатель": item["feature"],
            "Ожидается": item["expected"],
            "Получено": item["observed"],
            "Пройдено": item["passed"],
        }
        for item in validation["checks"]
    ])
    st.dataframe(protocol_df, use_container_width=True, hide_index=True)
    export_left, export_right = st.columns(2)
    with export_left:
        st.download_button(
            "Скачать протокол (CSV)",
            protocol_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="anatomy_of_images_synthetic_validation.csv",
            mime="text/csv",
        )
    with export_right:
        validation_json = {
            "application": "ANATOMY OF IMAGES",
            "application_version": __version__,
            "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
            "metric_passport_version": PASSPORT_VERSION,
            "summary": summary,
            "checks": validation["checks"],
            "scope_note": validation["scope_note"],
        }
        st.download_button(
            "Скачать протокол (JSON)",
            json.dumps(validation_json, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="anatomy_of_images_synthetic_validation.json",
            mime="application/json",
        )
    st.caption(validation["scope_note"])


elif page == "Пресеты":
    render_header("Пресеты", "Четыре редактируемые стартовые конфигурации, каждая отвечает на свой исследовательский вопрос.")
    st.info("Пресет — не профессиональный стандарт и не закрытый набор. Перед анализом можно изменить список показателей. Метрики описывают свойства цифровых изображений, а не психологические реакции.")
    for name, preset in PRESETS.items():
        with st.container(border=True):
            st.subheader(name)
            st.write(preset["purpose"])
            st.markdown("**Подходит для задач:**")
            for task in preset["tasks"]:
                st.markdown(f"- {task}")
            selected_metrics = st.multiselect(
                "Показатели этого пресета",
                options=preset["metric_keys"],
                default=preset["metric_keys"],
                format_func=lambda key: f"{metric_label(key)} · {key}",
                key=f"preset_metrics_{preset['id']}",
                help="Это стартовый набор. Снимите отметки или оставьте только нужные показатели.",
            )
            st.caption(f"Выбрано показателей: {len(selected_metrics)} из {len(preset['metric_keys'])}")
            with st.expander("Зачем нужны эти группы показателей"):
                st.write(", ".join(preset["families"]))
                st.caption(preset["note"])
    st.divider()
    st.subheader("Перед анализом нескольких изображений")
    st.markdown(f"**{CORPUS_AUDIT['title']}**")
    st.write(CORPUS_AUDIT["purpose"])
    st.markdown("\n".join(f"- {item}" for item in CORPUS_AUDIT["checks"]))
    st.caption(CORPUS_AUDIT["note"])


elif page == "Анализ чувствительности":
    render_header(
        "Анализ чувствительности",
        "Посмотрите, как меняются измеряемые характеристики при контролируемых изменениях одного синтетического изображения.",
    )
    st.info(
        "Здесь используются только встроенные искусственные образцы. Они не добавляются в ваш корпус, "
        "а результаты не являются универсальными оценками устойчивости для естественных изображений."
    )
    reference_set = build_sensitivity_reference_set()
    selected_reference_id = st.selectbox(
        "Структура контрольного изображения",
        list(reference_set),
        format_func=lambda key: reference_set[key]["title"],
    )
    selected_reference = reference_set[selected_reference_id]
    st.image(
        selected_reference["image"],
        caption=selected_reference["title"],
        use_container_width=True,
    )
    st.caption(selected_reference["description"])
    with st.spinner("Вычисляются контрольные варианты…"):
        sensitivity_df, sensitivity_summary, sensitivity_note = cached_sensitivity_payload(selected_reference_id)
    sensitivity_df = sensitivity_df.copy()
    sensitivity_df["reference_id"] = selected_reference_id
    sensitivity_df["reference_title"] = selected_reference["title"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Преобразований", sensitivity_summary["n_variants"])
    c2.metric("Показателей", sensitivity_summary["n_features"])
    c3.metric("Измерений", sensitivity_summary["n_measurements"])

    selected_feature = st.selectbox(
        "Показатель",
        SENSITIVITY_FEATURES,
        format_func=lambda key: f"{metric_label(key)} · {key}",
    )
    selected_data = sensitivity_df.loc[
        sensitivity_df["feature"] == selected_feature
    ].copy()
    selected_data["Вариант"] = selected_data["variant_id"]
    selected_data["Преобразование"] = selected_data["transformation"]
    selected_data["Уровень"] = selected_data["level"]
    selected_data["Параметры преобразования (JSON)"] = selected_data["parameters_json"]
    selected_data["Исходное значение"] = selected_data["baseline"]
    selected_data["После преобразования"] = selected_data["observed"]
    selected_data["Абсолютное изменение"] = selected_data["absolute_change"]
    selected_data["Относительное изменение, %"] = selected_data["relative_change_percent"]
    selected_data["MAE пикселей sRGB"] = selected_data["pixel_mae_srgb"]

    st.subheader("Профиль реакции выбранного показателя")
    st.bar_chart(
        selected_data.set_index("Вариант")[["Абсолютное изменение"]],
        horizontal=True,
    )
    st.dataframe(
        selected_data[
            [
                "Преобразование",
                "Уровень",
                "Параметры преобразования (JSON)",
                "Исходное значение",
                "После преобразования",
                "Абсолютное изменение",
                "Относительное изменение, %",
                "MAE пикселей sRGB",
                "width",
                "height",
            ]
        ].rename(columns={"width": "Ширина", "height": "Высота"}),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Знак абсолютного изменения показывает направление сдвига. "
        "Относительное изменение не рассчитывается для базовых значений, близких к нулю."
    )

    with st.expander("Все показатели и все преобразования"):
        st.dataframe(
            sensitivity_df,
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Экспорт профиля чувствительности")
    export_col1, export_col2 = st.columns(2)
    with export_col1:
        st.download_button(
            "Скачать результаты (CSV)",
            sensitivity_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="anatomy_of_images_sensitivity_profile.csv",
            mime="text/csv",
        )
    with export_col2:
        sensitivity_json = {
            "application": "ANATOMY OF IMAGES",
            "application_version": __version__,
            "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
            "metric_passport_version": PASSPORT_VERSION,
            "reference_id": selected_reference_id,
            "reference_title": selected_reference["title"],
            "reference_description": selected_reference["description"],
            "summary": sensitivity_summary,
            "method_note": sensitivity_note,
            "rows": sensitivity_df.astype(object).where(pd.notna(sensitivity_df), None).to_dict(orient="records"),
        }
        st.download_button(
            "Скачать результаты (JSON)",
            json.dumps(sensitivity_json, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"),
            file_name="anatomy_of_images_sensitivity_profile.json",
            mime="application/json",
        )
    st.caption(sensitivity_note)


elif page == "Библиотека методов":
    render_header("Справочник методов", "Понятные объяснения того, что измеряют показатели, как они рассчитываются и чего по ним нельзя заключать.")
    st.caption("Выберите семейство и показатель, чтобы открыть его паспорт.")
    families = list(dict.fromkeys(passport["family"] for passport in METRIC_PASSPORTS))
    selected_family = st.selectbox("Семейство", ["Все семейства"] + families)
    candidates = [
        passport for passport in METRIC_PASSPORTS
        if selected_family == "Все семейства" or passport["family"] == selected_family
    ]
    labels = {f"{passport['title']} · {passport['passport_id']}": passport for passport in candidates}
    selected_label = st.selectbox("Показатель", list(labels))
    render_metric_passport(labels[selected_label])


elif page == "Паспорта метрик":
    render_header("Паспорта метрик", "Операциональные определения, формулы, параметры реализации и ограничения каждого показателя.")
    st.caption(f"Реестр паспортов {PASSPORT_VERSION} · версия конвейера {FEATURE_PIPELINE_VERSION}")
    st.info("Паспорт описывает точную реализацию показателя в приложении. Наличие формулы и источника не означает, что показатель уже прошёл независимую валидацию.")
    families = list(dict.fromkeys(passport["family"] for passport in METRIC_PASSPORTS))
    selected_family = st.selectbox("Семейство", ["Все семейства"] + families)
    candidates = [
        passport for passport in METRIC_PASSPORTS
        if selected_family == "Все семейства" or passport["family"] == selected_family
    ]
    labels = {
        f"{passport['title']} · {passport['passport_id']}": passport
        for passport in candidates
    }
    selected_label = st.selectbox("Показатель", list(labels))
    selected_passport = labels[selected_label]
    render_metric_passport(selected_passport)
    st.divider()
    st.markdown("**Выходные переменные, связанные с паспортом**")
    st.code(", ".join(selected_passport["feature_keys"]))
    st.caption(f"Статус проверки: {selected_passport['validation_status']}")
    st.divider()
    st.subheader("Экспорт реестра")
    passport_bundle = {
        "application": "ANATOMY OF IMAGES",
        "application_version": __version__,
        "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
        "passport_schema_version": PASSPORT_VERSION,
        "references": REFERENCES,
        "passports": METRIC_PASSPORTS,
    }
    passport_rows = [
        {
            "passport_id": passport["passport_id"],
            "passport_version": passport["passport_version"],
            "title": passport["title"],
            "family": passport["family"],
            "feature_keys": "; ".join(passport["feature_keys"]),
            "property": passport["property"],
            "definition": passport["definition"],
            "formula": passport["formula"],
            "parameters": passport["parameters"],
            "preprocessing": passport["preprocessing"],
            "units": passport["units"],
            "expected_range": passport["expected_range"],
            "sensitivities": "; ".join(passport["sensitivities"]),
            "interpretation_limits": "; ".join(passport["interpretation_limits"]),
            "references": "; ".join(passport["references"]),
            "validation_status": passport["validation_status"],
        }
        for passport in METRIC_PASSPORTS
    ]
    export_col1, export_col2 = st.columns(2)
    with export_col1:
        st.download_button(
            "Скачать реестр паспортов (JSON)",
            json.dumps(passport_bundle, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="anatomy_of_images_metric_passports.json",
            mime="application/json",
        )
    with export_col2:
        st.download_button(
            "Скачать таблицу паспортов (CSV)",
            pd.DataFrame(passport_rows).to_csv(index=False).encode("utf-8-sig"),
            file_name="anatomy_of_images_metric_passports.csv",
            mime="text/csv",
        )


elif page == "Экспорт и отчёт":
    render_header("Экспорт и отчёт", "Скачайте результаты и конфигурацию текущей сессии.")
    records = current_records()
    if not records:
        show_empty_state()
    else:
        df = records_frame()
        st.metric("Записей в текущем корпусе", len(df))
        csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("Скачать все признаки (CSV)", csv_bytes, "anatomy_of_images_features.csv", "text/csv", type="primary")
        manifest = {
            "application": "ANATOMY OF IMAGES",
            "application_version": __version__,
            "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
            "metric_passport_version": PASSPORT_VERSION,
            "software_versions": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "pillow": PIL.__version__,
                "littlecms": features.version_module("littlecms2") or "unavailable",
                "scipy": scipy.__version__,
                "scikit_image": skimage.__version__,
                "streamlit": st.__version__,
            },
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "analysis_method": "classical image-processing features; no neural networks or semantic classification",
            "n_images": len(records),
            "groups": sorted({r["group"] for r in records}),
            "images": [
                {"image_id": r["image_id"], "filename": r["filename"], "group": r["group"], "sha256": r["sha256"], "duplicate_of": r.get("duplicate_of", ""), "original_size": list(r["original_size"]), "processed_size": list(r["processed_size"]), "max_side": r["max_side"], "color_profile": r.get("color_profile", {})}
                for r in records
            ],
            "preprocessing": {"orientation": "EXIF orientation applied", "colour": "Embedded ICC profiles converted to sRGB with LittleCMS perceptual intent; untagged RGB-like inputs assumed sRGB; unprofiled CMYK rejected", "transparency": "composited on white in linear-light sRGB", "resize": "proportional LANCZOS when longest side exceeds max_side", "grayscale": "scikit-image rgb2gray weighted conversion on sRGB-encoded values"},
            "interpretation_warning": "Computed values describe digital image files. They do not measure beauty, emotion, attention, preference, or psychological response.",
        }
        st.download_button("Скачать манифест воспроизводимости (JSON)", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"), "anatomy_of_images_manifest.json", "application/json")
        st.subheader("Предупреждения перед использованием результатов")
        st.markdown("- Проверьте происхождение и состав выборки.\n- Просмотрите точные и потенциальные дубликаты.\n- Не интерпретируйте описательные различия как причинные эффекты.\n- Сохраняйте версию приложения и параметры предобработки.\n- Не смешивайте показатели разных шкал без обоснования и стандартизации.")

st.markdown(
    '<div class="footer-note">ANATOMY OF IMAGES · Preview 0.8 · Классические методы анализа изображений. Файлы обрабатываются в памяти текущей сессии и не сохраняются приложением в постоянное хранилище.</div>',
    unsafe_allow_html=True,
)
