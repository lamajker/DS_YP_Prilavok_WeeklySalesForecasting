import logging
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


KEY_COLUMNS = [
    'store',
    'dept',
    'date'
]

HISTORY_FEATURE_COLUMNS = [
    'avg_sales_before',
    'median_sales_before',
    'sales_1week_ago',
    'sales_2week_ago',
    'sales_4week_ago',
    'mean_sales_4week',
    'mean_sales_8week',
    'mean_sales_12week'
]

MODEL_FEATURE_COLUMNS = [
    'store',
    'dept',
    'is_holiday',
    'type',
    'size',
    'avg_sales_before',
    'median_sales_before',
    'sales_1week_ago',
    'sales_2week_ago',
    'sales_4week_ago',
    'mean_sales_4week',
    'mean_sales_8week',
    'mean_sales_12week'
]

CATEGORICAL_FEATURES = [
    'store',
    'dept',
    'type',
    'is_holiday'
]


def _validate_columns(
    data: pd.DataFrame,
    required_columns: Sequence[str]
) -> None:
    """
    Проверяет наличие обязательных столбцов.
    """

    missing_columns = sorted(
        set(required_columns)
        - set(data.columns)
    )

    if missing_columns:
        raise KeyError(
            'В данных отсутствуют обязательные столбцы: '
            + ', '.join(missing_columns)
        )


def _normalize_base_types(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Приводит ключевые столбцы к единым типам.
    """

    result = data.copy()

    result['date'] = pd.to_datetime(
        result['date'],
        errors='raise'
    )

    for column in ['store', 'dept']:
        if result[column].isna().any():
            raise ValueError(
                f'В столбце {column} обнаружены пропуски'
            )

        result[column] = pd.to_numeric(
            result[column],
            errors='raise'
        ).astype('int64')

    result['weekly_sales'] = pd.to_numeric(
        result['weekly_sales'],
        errors='coerce'
    )

    result['size'] = pd.to_numeric(
        result['size'],
        errors='coerce'
    )

    return result


def handle_anomalous_sales(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Заменяет отрицательные исторические продажи на ноль.
    """

    result = data.copy()

    negative_mask = (
        result['weekly_sales'].notna()
        & result['weekly_sales'].lt(0)
    )

    negative_count = int(
        negative_mask.sum()
    )

    if negative_count:
        logger.warning(
            'Отрицательные продажи заменены на ноль. '
            'Количество строк: %d',
            negative_count
        )

        result.loc[
            negative_mask,
            'weekly_sales'
        ] = 0.0

    return result


def fill_base_missing_values(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Заполняет пропуски в базовых признаках.

    Числовой признак size заполняется средним
    по историческим данным, категориальный type
    заполняется наиболее частым значением.
    """

    result = data.copy()

    history_mask = (
        result['weekly_sales'].notna()
    )

    if result['size'].isna().any():
        size_mean = result.loc[
            history_mask,
            'size'
        ].mean()

        if pd.isna(size_mean):
            raise ValueError(
                'Не удалось рассчитать '
                'среднее значение size'
            )

        result['size'] = (
            result['size']
            .fillna(size_mean)
        )

    if result['type'].isna().any():
        type_mode = (
            result.loc[
                history_mask,
                'type'
            ]
            .dropna()
            .mode()
        )

        if type_mode.empty:
            raise ValueError(
                'Не удалось определить '
                'наиболее частое значение type'
            )

        result['type'] = (
            result['type']
            .fillna(type_mode.iloc[0])
        )

    if result['is_holiday'].isna().any():
        result['is_holiday'] = (
            result['is_holiday']
            .fillna(False)
        )

    return result


def create_temporal_features(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Создает календарные признаки из столбца date.
    """

    result = data.copy()

    result['day_of_week'] = (
        result['date']
        .dt.dayofweek
        .astype('int8')
    )

    result['month'] = (
        result['date']
        .dt.month
        .astype('int8')
    )

    result['quarter'] = (
        result['date']
        .dt.quarter
        .astype('int8')
    )

    result['year'] = (
        result['date']
        .dt.year
        .astype('int16')
    )

    result['week_of_year'] = (
        result['date']
        .dt.isocalendar()
        .week
        .astype('int16')
    )

    return result


def create_avg_sales_feature(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Создает среднее и медиану по всей прошлой
    истории каждой комбинации store - dept.

    Текущая неделя исключается через shift(1).
    """

    result = (
        data
        .copy()
        .drop(
            columns=[
                'avg_sales_before',
                'median_sales_before'
            ],
            errors='ignore'
        )
        .sort_values(
            KEY_COLUMNS,
            kind='mergesort'
        )
        .reset_index(drop=True)
    )

    grouped_sales = result.groupby(
        ['store', 'dept'],
        sort=False
    )['weekly_sales']

    result['avg_sales_before'] = (
        grouped_sales
        .transform(
            lambda series: (
                series
                .shift(1)
                .expanding(min_periods=1)
                .mean()
            )
        )
    )

    result['median_sales_before'] = (
        grouped_sales
        .transform(
            lambda series: (
                series
                .shift(1)
                .expanding(min_periods=1)
                .median()
            )
        )
    )

    return result


def create_lag_features(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Создает лаги на 1, 2 и 4 календарные недели.
    """

    lag_periods = {
        1: 'sales_1week_ago',
        2: 'sales_2week_ago',
        4: 'sales_4week_ago'
    }

    result = (
        data
        .copy()
        .drop(
            columns=list(
                lag_periods.values()
            ),
            errors='ignore'
        )
        .sort_values(
            KEY_COLUMNS,
            kind='mergesort'
        )
        .reset_index(drop=True)
    )

    sales_history = result[
        [
            'store',
            'dept',
            'date',
            'weekly_sales'
        ]
    ].copy()

    for lag_weeks, feature_name in lag_periods.items():
        lag_table = sales_history.rename(
            columns={
                'weekly_sales': feature_name
            }
        )

        lag_table['date'] = (
            lag_table['date']
            + pd.Timedelta(
                weeks=lag_weeks
            )
        )

        result = result.merge(
            lag_table,
            on=KEY_COLUMNS,
            how='left',
            validate='one_to_one'
        )

    return (
        result
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )


def create_rolling_features(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Создает скользящие средние за предыдущие
    4, 8 и 12 календарных недель.

    Текущая неделя в расчет не входит.
    """

    rolling_windows = {
        4: 'mean_sales_4week',
        8: 'mean_sales_8week',
        12: 'mean_sales_12week'
    }

    result = (
        data
        .copy()
        .drop(
            columns=list(
                rolling_windows.values()
            ),
            errors='ignore'
        )
        .sort_values(
            KEY_COLUMNS,
            kind='mergesort'
        )
        .reset_index(drop=True)
    )

    rolling_source = result[
        [
            'store',
            'dept',
            'date',
            'weekly_sales'
        ]
    ].copy()

    for window_weeks, feature_name in rolling_windows.items():
        rolling_table = (
            rolling_source
            .set_index('date')
            .groupby(
                ['store', 'dept'],
                sort=False
            )['weekly_sales']
            .rolling(
                window=f'{window_weeks * 7}D',
                min_periods=window_weeks,
                closed='left'
            )
            .mean()
            .rename(feature_name)
            .reset_index()
        )

        result = result.merge(
            rolling_table,
            on=KEY_COLUMNS,
            how='left',
            validate='one_to_one'
        )

    return (
        result
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )


def preprocess_data(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Выполняет предобработку, совпадающую
    с исследовательской частью проекта.

    Функция исправляет отрицательные продажи,
    заполняет базовые пропуски и создает
    календарные, агрегированные, лаговые
    и скользящие признаки.
    """

    required_columns = [
        'store',
        'dept',
        'date',
        'weekly_sales',
        'is_holiday',
        'type',
        'size'
    ]

    _validate_columns(
        data,
        required_columns
    )

    result = _normalize_base_types(data)
    result = handle_anomalous_sales(result)
    result = fill_base_missing_values(result)
    result = create_temporal_features(result)
    result = create_avg_sales_feature(result)
    result = create_lag_features(result)
    result = create_rolling_features(result)

    return (
        result
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )


def split_inference_sources(
    data: pd.DataFrame,
    first_plan_date: pd.Timestamp
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Разделяет подготовленные данные на историю
    продаж и будущий план.

    Полный набор лагов для будущего горизонта
    здесь не сохраняется, так как он будет
    пересчитываться рекурсивно после каждого
    полученного прогноза.
    """

    first_plan_date = pd.Timestamp(
        first_plan_date
    )

    prepared = preprocess_data(data)

    history = prepared.loc[
        (
            prepared['date']
            < first_plan_date
        )
        & prepared['weekly_sales'].notna(),
        [
            'store',
            'dept',
            'date',
            'weekly_sales'
        ]
    ].copy()

    plan = prepared.loc[
        prepared['date']
        >= first_plan_date,
        [
            'store',
            'dept',
            'date',
            'is_holiday',
            'type',
            'size'
        ]
    ].copy()

    if history.empty:
        raise ValueError(
            'История продаж для инференса '
            'оказалась пустой'
        )

    if plan.empty:
        raise ValueError(
            'План для инференса оказался пустым'
        )

    if history.duplicated(
        KEY_COLUMNS
    ).any():
        raise ValueError(
            'В истории есть дубликаты '
            'по store - dept - date'
        )

    if plan.duplicated(
        KEY_COLUMNS
    ).any():
        raise ValueError(
            'В плане есть дубликаты '
            'по store - dept - date'
        )

    return (
        history
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True),

        plan
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )


def create_features_for_forecast_date(
    current_rows: pd.DataFrame,
    sales_history: pd.DataFrame,
    forecast_date: pd.Timestamp
) -> pd.DataFrame:
    """
    Создает признаки для одной даты
    рекурсивного прогноза.
    """

    forecast_date = pd.Timestamp(
        forecast_date
    )

    history_before_date = (
        sales_history.loc[
            sales_history['date']
            < forecast_date
        ]
        .copy()
    )

    result = current_rows[
        [
            'store',
            'dept',
            'date',
            'is_holiday',
            'type',
            'size'
        ]
    ].copy()

    # Сохраняем исходный порядок строк,
    # чтобы прогнозы соответствовали объектам

    result['_row_order'] = np.arange(
        result.shape[0]
    )

    historical_aggregates = (
        history_before_date
        .groupby(
            ['store', 'dept'],
            as_index=False
        )
        .agg(
            avg_sales_before=(
                'weekly_sales',
                'mean'
            ),
            median_sales_before=(
                'weekly_sales',
                'median'
            )
        )
    )

    result = result.merge(
        historical_aggregates,
        on=['store', 'dept'],
        how='left',
        validate='one_to_one'
    )

    lag_mapping = {
        1: 'sales_1week_ago',
        2: 'sales_2week_ago',
        4: 'sales_4week_ago'
    }

    for lag_weeks, feature_name in lag_mapping.items():
        lag_date = (
            forecast_date
            - pd.Timedelta(
                weeks=lag_weeks
            )
        )

        lag_values = (
            history_before_date.loc[
                history_before_date['date']
                == lag_date,
                [
                    'store',
                    'dept',
                    'weekly_sales'
                ]
            ]
            .rename(
                columns={
                    'weekly_sales':
                    feature_name
                }
            )
        )

        result = result.merge(
            lag_values,
            on=['store', 'dept'],
            how='left',
            validate='one_to_one'
        )

    rolling_mapping = {
        4: 'mean_sales_4week',
        8: 'mean_sales_8week',
        12: 'mean_sales_12week'
    }

    for window_weeks, feature_name in rolling_mapping.items():
        window_start = (
            forecast_date
            - pd.Timedelta(
                weeks=window_weeks
            )
        )

        window_history = (
            history_before_date.loc[
                history_before_date[
                    'date'
                ].between(
                    window_start,
                    forecast_date,
                    inclusive='left'
                )
            ]
        )

        rolling_values = (
            window_history
            .groupby(
                ['store', 'dept'],
                as_index=False
            )
            .agg(
                rolling_mean=(
                    'weekly_sales',
                    'mean'
                ),
                observation_count=(
                    'weekly_sales',
                    'count'
                )
            )
        )

        # Для окна требуется полное количество
        # недельных наблюдений

        rolling_values[feature_name] = (
            rolling_values[
                'rolling_mean'
            ]
            .where(
                rolling_values[
                    'observation_count'
                ] >= window_weeks
            )
        )

        rolling_values = rolling_values[
            [
                'store',
                'dept',
                feature_name
            ]
        ]

        result = result.merge(
            rolling_values,
            on=['store', 'dept'],
            how='left',
            validate='one_to_one'
        )

    return (
        result
        .sort_values('_row_order')
        .drop(columns='_row_order')
        .reset_index(drop=True)
    )


def fill_history_feature_gaps(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Заполняет нулями отсутствующие исторические
    признаки.

    Это резервная логика для новых отделов
    и временных разрывов в истории.
    """

    result = data.copy()

    available_columns = [
        column
        for column in HISTORY_FEATURE_COLUMNS
        if column in result.columns
    ]

    missing_count = int(
        result[
            available_columns
        ]
        .isna()
        .sum()
        .sum()
    )

    if missing_count:
        logger.warning(
            'Исторические признаки заполнены нулями. '
            'Количество значений: %d',
            missing_count
        )

    result[available_columns] = (
        result[
            available_columns
        ]
        .fillna(0.0)
    )

    return result


def prepare_catboost_features(
    data: pd.DataFrame,
    categorical_columns: Sequence[str]
) -> pd.DataFrame:
    """
    Приводит категориальные признаки
    к строковому типу.
    """

    result = data.copy()

    for column in categorical_columns:
        if column not in result.columns:
            raise KeyError(
                f'Категориальный признак '
                f'{column} отсутствует'
            )

        result[column] = (
            result[column]
            .astype(str)
        )

    return result


def make_recursive_forecast(
    model,
    plan_data: pd.DataFrame,
    initial_sales_history: pd.DataFrame,
    feature_columns: Sequence[str],
    categorical_columns: Sequence[str]
) -> pd.DataFrame:
    """
    Последовательно прогнозирует все даты из plan.

    Прогноз текущей недели добавляется в рабочую
    историю и используется при создании признаков
    следующей недели.
    """

    working_history = (
        initial_sales_history
        .copy()
    )

    working_history['date'] = pd.to_datetime(
        working_history['date'],
        errors='raise'
    )

    working_history = (
        working_history
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    plan = plan_data.copy()

    plan['date'] = pd.to_datetime(
        plan['date'],
        errors='raise'
    )

    plan = (
        plan
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    if working_history.duplicated(
        KEY_COLUMNS
    ).any():
        raise ValueError(
            'В рабочей истории есть дубликаты '
            'по store - dept - date'
        )

    if plan.duplicated(
        KEY_COLUMNS
    ).any():
        raise ValueError(
            'В плане есть дубликаты '
            'по store - dept - date'
        )

    forecast_parts: List[pd.DataFrame] = []

    forecast_dates = (
        plan['date']
        .sort_values()
        .unique()
    )

    for forecast_step, forecast_date in enumerate(
        forecast_dates,
        start=1
    ):
        forecast_date = pd.Timestamp(
            forecast_date
        )

        current_rows = plan.loc[
            plan['date']
            == forecast_date
        ].copy()

        current_features = (
            create_features_for_forecast_date(
                current_rows=current_rows,
                sales_history=working_history,
                forecast_date=forecast_date
            )
        )

        missing_model_columns = sorted(
            set(feature_columns)
            - set(current_features.columns)
        )

        if missing_model_columns:
            raise KeyError(
                'Не созданы признаки модели: '
                + ', '.join(
                    missing_model_columns
                )
            )

        model_matrix = current_features[
            list(feature_columns)
        ].copy()

        model_matrix = fill_history_feature_gaps(
            model_matrix
        )

        remaining_missing = (
            model_matrix
            .isna()
            .sum()
        )

        remaining_missing = (
            remaining_missing[
                remaining_missing > 0
            ]
        )

        if not remaining_missing.empty:
            missing_description = ', '.join(
                f'{feature}: {count}'
                for feature, count
                in remaining_missing.items()
            )

            raise ValueError(
                'После предобработки остались пропуски: '
                + missing_description
            )

        model_matrix = prepare_catboost_features(
            model_matrix,
            categorical_columns
        )

        predictions = np.asarray(
            model.predict(model_matrix),
            dtype=float
        )

        # Продажи не могут быть отрицательными

        predictions = np.clip(
            predictions,
            a_min=0.0,
            a_max=None
        )

        forecast_result = current_rows[
            [
                'store',
                'dept',
                'date'
            ]
        ].copy()

        forecast_result[
            'forecast_step'
        ] = forecast_step

        forecast_result[
            'predicted_weekly_sales'
        ] = predictions

        forecast_parts.append(
            forecast_result
        )

        # Прогноз текущей недели становится
        # частью истории для следующего шага

        predicted_history = current_rows[
            [
                'store',
                'dept',
                'date'
            ]
        ].copy()

        predicted_history[
            'weekly_sales'
        ] = predictions

        working_history = pd.concat(
            [
                working_history,
                predicted_history
            ],
            ignore_index=True
        )

    return (
        pd.concat(
            forecast_parts,
            ignore_index=True
        )
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )