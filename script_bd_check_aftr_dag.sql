/* ============================================================
   ПРОВЕРКА РЕЗУЛЬТАТОВ ПАКЕТНОГО ИНФЕРЕНСА

   Таблица с прогнозами:
       public.predictions

   Таблица с планом:
       public.plan

   Ожидаемые параметры:
       количество строк: 115064
       минимальная дата: 2025-11-02
       максимальная дата: 2026-07-26
       количество уникальных дат: 39
       пропуски прогнозов: 0
       отрицательные прогнозы: 0
       дубликаты: отсутствуют
       отсутствующие прогнозы: 0
   ============================================================ */


/* ------------------------------------------------------------
   1. Проверка количества строк и периода прогнозирования
   ------------------------------------------------------------ */

SELECT
    COUNT(*) AS row_count,
    MIN(date) AS date_min,
    MAX(date) AS date_max,
    COUNT(DISTINCT date) AS unique_dates,

    /* Автоматическая проверка ожидаемого количества строк */
    CASE
        WHEN COUNT(*) = 115064
            THEN 'OK'
        ELSE 'ERROR'
    END AS row_count_check,

    /* Автоматическая проверка начальной даты */
    CASE
        WHEN MIN(date) = DATE '2025-11-02'
            THEN 'OK'
        ELSE 'ERROR'
    END AS date_min_check,

    /* Автоматическая проверка конечной даты */
    CASE
        WHEN MAX(date) = DATE '2026-07-26'
            THEN 'OK'
        ELSE 'ERROR'
    END AS date_max_check,

    /* Автоматическая проверка количества недель */
    CASE
        WHEN COUNT(DISTINCT date) = 39
            THEN 'OK'
        ELSE 'ERROR'
    END AS unique_dates_check

FROM public.predictions;


/* ------------------------------------------------------------
   2. Проверка пропусков и отрицательных прогнозов

   Ожидается:
       null_predictions = 0
       negative_predictions = 0
   ------------------------------------------------------------ */

SELECT
    COUNT(*) FILTER (
        WHERE predicted_weekly_sales IS NULL
    ) AS null_predictions,

    COUNT(*) FILTER (
        WHERE predicted_weekly_sales < 0
    ) AS negative_predictions,

    CASE
        WHEN COUNT(*) FILTER (
            WHERE predicted_weekly_sales IS NULL
        ) = 0
            THEN 'OK'
        ELSE 'ERROR'
    END AS null_predictions_check,

    CASE
        WHEN COUNT(*) FILTER (
            WHERE predicted_weekly_sales < 0
        ) = 0
            THEN 'OK'
        ELSE 'ERROR'
    END AS negative_predictions_check

FROM public.predictions;


/* ------------------------------------------------------------
   3. Проверка дубликатов

   Уникальность определяется по комбинации:
       store + dept + date

   Запрос не должен возвращать ни одной строки.
   ------------------------------------------------------------ */

SELECT
    store,
    dept,
    date,
    COUNT(*) AS row_count

FROM public.predictions

GROUP BY
    store,
    dept,
    date

HAVING COUNT(*) > 1

ORDER BY
    date,
    store,
    dept;


/* ------------------------------------------------------------
   4. Проверка соответствия количества строк таблице plan

   Ожидается:
       plan_rows = prediction_rows
   ------------------------------------------------------------ */

SELECT
    plan_stats.plan_rows,
    prediction_stats.prediction_rows,

    plan_stats.plan_rows
        - prediction_stats.prediction_rows
        AS row_count_difference,

    CASE
        WHEN plan_stats.plan_rows
            = prediction_stats.prediction_rows
            THEN 'OK'
        ELSE 'ERROR'
    END AS row_count_match_check

FROM (
    SELECT COUNT(*) AS plan_rows
    FROM public.plan
) AS plan_stats

CROSS JOIN (
    SELECT COUNT(*) AS prediction_rows
    FROM public.predictions
) AS prediction_stats;


/* ------------------------------------------------------------
   5. Проверка отсутствующих прогнозов

   Ищем строки из public.plan, для которых отсутствует прогноз
   с такой же комбинацией:
       store + dept + date

   Ожидается:
       missing_predictions = 0
   ------------------------------------------------------------ */

SELECT
    COUNT(*) AS missing_predictions,

    CASE
        WHEN COUNT(*) = 0
            THEN 'OK'
        ELSE 'ERROR'
    END AS missing_predictions_check

FROM public.plan AS plan

LEFT JOIN public.predictions AS prediction
    ON plan.store = prediction.store
    AND plan.dept = prediction.dept
    AND plan.date = prediction.date

WHERE prediction.store IS NULL;


/* ------------------------------------------------------------
   6. Итоговая сводная проверка

   Возвращает одну строку с общим статусом всех основных тестов.
   Значение ALL_CHECKS_PASSED означает, что все проверки пройдены.
   ------------------------------------------------------------ */

WITH prediction_stats AS (
    SELECT
        COUNT(*) AS row_count,
        MIN(date) AS date_min,
        MAX(date) AS date_max,
        COUNT(DISTINCT date) AS unique_dates,
        COUNT(*) FILTER (
            WHERE predicted_weekly_sales IS NULL
        ) AS null_predictions,
        COUNT(*) FILTER (
            WHERE predicted_weekly_sales < 0
        ) AS negative_predictions
    FROM public.predictions
),

duplicate_stats AS (
    SELECT
        COUNT(*) AS duplicate_groups
    FROM (
        SELECT
            store,
            dept,
            date
        FROM public.predictions
        GROUP BY
            store,
            dept,
            date
        HAVING COUNT(*) > 1
    ) AS duplicates
),

plan_stats AS (
    SELECT
        COUNT(*) AS plan_rows
    FROM public.plan
),

missing_stats AS (
    SELECT
        COUNT(*) AS missing_predictions
    FROM public.plan AS plan
    LEFT JOIN public.predictions AS prediction
        ON plan.store = prediction.store
        AND plan.dept = prediction.dept
        AND plan.date = prediction.date
    WHERE prediction.store IS NULL
)

SELECT
    prediction_stats.row_count,
    prediction_stats.date_min,
    prediction_stats.date_max,
    prediction_stats.unique_dates,
    prediction_stats.null_predictions,
    prediction_stats.negative_predictions,
    duplicate_stats.duplicate_groups,
    plan_stats.plan_rows,
    missing_stats.missing_predictions,

    CASE
        WHEN prediction_stats.row_count = 115064
            AND prediction_stats.date_min = DATE '2025-11-02'
            AND prediction_stats.date_max = DATE '2026-07-26'
            AND prediction_stats.unique_dates = 39
            AND prediction_stats.null_predictions = 0
            AND prediction_stats.negative_predictions = 0
            AND duplicate_stats.duplicate_groups = 0
            AND plan_stats.plan_rows = prediction_stats.row_count
            AND missing_stats.missing_predictions = 0
        THEN 'ALL_CHECKS_PASSED'
        ELSE 'CHECKS_FAILED'
    END AS overall_status

FROM prediction_stats
CROSS JOIN duplicate_stats
CROSS JOIN plan_stats
CROSS JOIN missing_stats;