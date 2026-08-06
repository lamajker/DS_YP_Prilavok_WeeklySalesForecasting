"""
DAG пакетного прогнозирования недельных продаж
для проекта «Прилавок».

Пайплайн:
1. Создание inference_data_temp в Postgres.
2. Предобработка истории и плана.
3. Проверка модели CatBoost в S3.
4. Рекурсивный batch-инференс.
5. Запись результатов в Postgres.

Большие таблицы через XCom не передаются.
XCom содержит только даты, ключи S3
и небольшие метаданные.
"""

from datetime import datetime, timedelta
import gzip
import io
import logging
import pickle
import re

import boto3
import pandas as pd

from airflow import DAG
from airflow.models import Variable
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.hooks.postgres import (
    PostgresHook
)

from psycopg2.extras import execute_values

from preprocessing import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURE_COLUMNS,
    make_recursive_forecast,
    split_inference_sources
)


logger = logging.getLogger(__name__)


DAG_ID = 'sales_prediction_batch_inference'

POSTGRES_CONN_ID = 'postgres_sales_db'

TEMP_TABLE = (
    'public.inference_data_temp'
)

PREDICTIONS_TABLE = (
    'public.predictions'
)

S3_ENDPOINT_URL = (
    'https://storage.yandexcloud.net'
)

S3_REGION = 'ru-central1'


def get_s3_client_and_bucket():
    """
    Создает S3-клиент на основании Airflow Variables.
    """

    access_key = Variable.get(
        's3_access_key'
    )

    secret_key = Variable.get(
        's3_secret_key'
    )

    bucket_name = Variable.get(
        's3_bucket_name'
    )

    client = boto3.client(
        's3',
        endpoint_url=S3_ENDPOINT_URL,
        region_name=S3_REGION,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key
    )

    return client, bucket_name


def get_run_prefix(
    context
) -> str:
    """
    Возвращает уникальный префикс S3
    для конкретного запуска DAG.
    """

    run_id = context['run_id']

    safe_run_id = re.sub(
        r'[^A-Za-z0-9._=-]+',
        '_',
        run_id
    )

    return (
        f'{DAG_ID}/'
        f'run_id={safe_run_id}'
    )


def upload_dataframe_to_s3(
    dataframe: pd.DataFrame,
    s3_client,
    bucket_name: str,
    object_key: str
) -> None:
    """
    Сохраняет DataFrame в S3
    как CSV с gzip-сжатием.
    """

    csv_bytes = dataframe.to_csv(
        index=False,
        date_format='%Y-%m-%d'
    ).encode('utf-8')

    compressed_bytes = gzip.compress(
        csv_bytes
    )

    s3_client.put_object(
        Bucket=bucket_name,
        Key=object_key,
        Body=compressed_bytes,
        ContentType='text/csv',
        ContentEncoding='gzip'
    )


def download_dataframe_from_s3(
    s3_client,
    bucket_name: str,
    object_key: str
) -> pd.DataFrame:
    """
    Загружает gzip CSV из S3 в DataFrame.
    """

    response = s3_client.get_object(
        Bucket=bucket_name,
        Key=object_key
    )

    compressed_bytes = (
        response['Body']
        .read()
    )

    csv_bytes = gzip.decompress(
        compressed_bytes
    )

    return pd.read_csv(
        io.BytesIO(csv_bytes),
        parse_dates=['date']
    )


def load_pickle_from_s3(
    s3_client,
    bucket_name: str,
    object_key: str
):
    """
    Загружает pickle-объект из S3.
    """

    response = s3_client.get_object(
        Bucket=bucket_name,
        Key=object_key
    )

    return pickle.loads(
        response['Body'].read()
    )


def load_data_from_postgres(
    postgres_conn_id: str,
    **context
) -> None:
    """
    Создает inference_data_temp из sales и plan.

    К данным присоединяются таблицы stores
    и features. В XCom передается только
    первая дата плана.
    """

    hook = PostgresHook(
        postgres_conn_id=postgres_conn_id
    )

    connection = hook.get_conn()

    create_table_sql = f"""
        DROP TABLE IF EXISTS {TEMP_TABLE};

        CREATE TABLE {TEMP_TABLE} AS

        SELECT
            sales.store::INT AS store,
            sales.dept::INT AS dept,
            sales.date::DATE AS date,
            sales.weekly_sales::DOUBLE PRECISION
                AS weekly_sales,
            sales.is_holiday::BOOLEAN
                AS is_holiday,
            stores.type::TEXT AS type,
            stores.size::DOUBLE PRECISION AS size,
            features.temperature::DOUBLE PRECISION
                AS temperature,
            features.fuel_price::DOUBLE PRECISION
                AS fuel_price,
            features.factor1::DOUBLE PRECISION
                AS factor1,
            features.factor2::DOUBLE PRECISION
                AS factor2,
            features.factor3::DOUBLE PRECISION
                AS factor3,
            features.factor4::DOUBLE PRECISION
                AS factor4,
            features.factor5::DOUBLE PRECISION
                AS factor5,
            features.cpi::DOUBLE PRECISION
                AS cpi,
            features.unemployment::DOUBLE PRECISION
                AS unemployment,
            FALSE AS is_plan

        FROM public.sales AS sales

        LEFT JOIN public.stores AS stores
            ON sales.store = stores.store

        LEFT JOIN public.features AS features
            ON sales.store = features.store
            AND sales.dept = features.dept
            AND sales.date = features.date

        UNION ALL

        SELECT
            plan.store::INT AS store,
            plan.dept::INT AS dept,
            plan.date::DATE AS date,
            NULL::DOUBLE PRECISION
                AS weekly_sales,
            plan.is_holiday::BOOLEAN
                AS is_holiday,
            stores.type::TEXT AS type,
            stores.size::DOUBLE PRECISION AS size,
            features.temperature::DOUBLE PRECISION
                AS temperature,
            features.fuel_price::DOUBLE PRECISION
                AS fuel_price,
            features.factor1::DOUBLE PRECISION
                AS factor1,
            features.factor2::DOUBLE PRECISION
                AS factor2,
            features.factor3::DOUBLE PRECISION
                AS factor3,
            features.factor4::DOUBLE PRECISION
                AS factor4,
            features.factor5::DOUBLE PRECISION
                AS factor5,
            features.cpi::DOUBLE PRECISION
                AS cpi,
            features.unemployment::DOUBLE PRECISION
                AS unemployment,
            TRUE AS is_plan

        FROM public.plan AS plan

        LEFT JOIN public.stores AS stores
            ON plan.store = stores.store

        LEFT JOIN public.features AS features
            ON plan.store = features.store
            AND plan.dept = features.dept
            AND plan.date = features.date;

        CREATE INDEX
            inference_data_temp_store_dept_date_idx
        ON {TEMP_TABLE} (
            store,
            dept,
            date
        );
    """

    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    create_table_sql
                )
    finally:
        connection.close()

    (
        row_count,
        min_date,
        max_date
    ) = hook.get_first(
        f"""
            SELECT
                COUNT(*),
                MIN(date),
                MAX(date)
            FROM {TEMP_TABLE};
        """
    )

    first_plan_date = hook.get_first(
        """
            SELECT MIN(date)
            FROM public.plan;
        """
    )[0]

    if first_plan_date is None:
        raise ValueError(
            'Таблица plan не содержит дат'
        )

    logger.info(
        'Таблица %s создана. Строк: %d',
        TEMP_TABLE,
        row_count
    )

    logger.info(
        'Диапазон дат: %s - %s',
        min_date,
        max_date
    )

    logger.info(
        'Первая дата плана: %s',
        first_plan_date
    )

    context['ti'].xcom_push(
        key='first_plan_date',
        value=first_plan_date.isoformat()
    )


def preprocess_features(
    postgres_conn_id: str,
    **context
) -> None:
    """
    Читает inference_data_temp, выполняет
    предобработку и сохраняет историю
    и план в S3.
    """

    first_plan_date = (
        context['ti']
        .xcom_pull(
            task_ids=(
                'load_data_from_postgres'
            ),
            key='first_plan_date'
        )
    )

    if not first_plan_date:
        raise ValueError(
            'Не получена первая дата '
            'плана из XCom'
        )

    hook = PostgresHook(
        postgres_conn_id=postgres_conn_id
    )

    source_data = hook.get_pandas_df(
        f"""
            SELECT *
            FROM {TEMP_TABLE}
            ORDER BY store, dept, date;
        """
    )

    history_data, plan_data = (
        split_inference_sources(
            data=source_data,
            first_plan_date=pd.Timestamp(
                first_plan_date
            )
        )
    )

    s3_client, bucket_name = (
        get_s3_client_and_bucket()
    )

    run_prefix = get_run_prefix(
        context
    )

    history_key = (
        f'{run_prefix}/'
        f'sales_history.csv.gz'
    )

    plan_key = (
        f'{run_prefix}/'
        f'plan_preprocessed.csv.gz'
    )

    upload_dataframe_to_s3(
        dataframe=history_data,
        s3_client=s3_client,
        bucket_name=bucket_name,
        object_key=history_key
    )

    upload_dataframe_to_s3(
        dataframe=plan_data,
        s3_client=s3_client,
        bucket_name=bucket_name,
        object_key=plan_key
    )

    # После успешной загрузки в S3
    # промежуточная таблица больше не нужна

    hook.run(
        f'DROP TABLE IF EXISTS {TEMP_TABLE};'
    )

    logger.info(
        'История сохранена в S3. Строк: %d',
        len(history_data)
    )

    logger.info(
        'План сохранен в S3. Строк: %d',
        len(plan_data)
    )

    logger.info(
        'Период плана: %s - %s',
        plan_data['date'].min(),
        plan_data['date'].max()
    )

    context['ti'].xcom_push(
        key='history_s3_key',
        value=history_key
    )

    context['ti'].xcom_push(
        key='plan_s3_key',
        value=plan_key
    )


def load_model_from_s3(
    **context
) -> None:
    """
    Проверяет модель в S3 и передает
    через XCom только ключ объекта.
    """

    s3_client, bucket_name = (
        get_s3_client_and_bucket()
    )

    model_key = Variable.get(
        's3_model_key',
        default_var='catboost_model.pkl'
    )

    model_info = s3_client.head_object(
        Bucket=bucket_name,
        Key=model_key
    )

    model = load_pickle_from_s3(
        s3_client=s3_client,
        bucket_name=bucket_name,
        object_key=model_key
    )

    if not hasattr(
        model,
        'predict'
    ):
        raise TypeError(
            'Загруженный объект '
            'не поддерживает predict()'
        )

    model_features = list(
        model.feature_names_
    )

    if (
        model_features
        != MODEL_FEATURE_COLUMNS
    ):
        raise ValueError(
            'Список признаков модели '
            'не совпадает с preprocessing.py. '
            f'Модель: {model_features}. '
            f'Ожидалось: {MODEL_FEATURE_COLUMNS}'
        )

    logger.info(
        'Модель найдена в S3: s3://%s/%s',
        bucket_name,
        model_key
    )

    logger.info(
        'Размер модели: %d байт',
        model_info['ContentLength']
    )

    logger.info(
        'Признаки модели: %s',
        model_features
    )

    context['ti'].xcom_push(
        key='model_s3_key',
        value=model_key
    )


def run_batch_inference(
    **context
) -> None:
    """
    Выполняет рекурсивный прогноз
    для всего горизонта plan.
    """

    history_key = (
        context['ti']
        .xcom_pull(
            task_ids='preprocess_features',
            key='history_s3_key'
        )
    )

    plan_key = (
        context['ti']
        .xcom_pull(
            task_ids='preprocess_features',
            key='plan_s3_key'
        )
    )

    model_key = (
        context['ti']
        .xcom_pull(
            task_ids='load_model_from_s3',
            key='model_s3_key'
        )
    )

    if not all([
        history_key,
        plan_key,
        model_key
    ]):
        raise ValueError(
            'Не получены необходимые '
            'ключи S3 из XCom'
        )

    s3_client, bucket_name = (
        get_s3_client_and_bucket()
    )

    history_data = (
        download_dataframe_from_s3(
            s3_client,
            bucket_name,
            history_key
        )
    )

    plan_data = (
        download_dataframe_from_s3(
            s3_client,
            bucket_name,
            plan_key
        )
    )

    model = load_pickle_from_s3(
        s3_client,
        bucket_name,
        model_key
    )

    model_features = list(
        model.feature_names_
    )

    if (
        model_features
        != MODEL_FEATURE_COLUMNS
    ):
        raise ValueError(
            'Модель использует '
            'неожиданный набор признаков'
        )

    predictions = make_recursive_forecast(
        model=model,
        plan_data=plan_data,
        initial_sales_history=history_data,
        feature_columns=model_features,
        categorical_columns=(
            CATEGORICAL_FEATURES
        )
    )

    if (
        len(predictions)
        != len(plan_data)
    ):
        raise ValueError(
            'Количество прогнозов '
            'не совпадает с количеством '
            'строк plan'
        )

    run_prefix = get_run_prefix(
        context
    )

    predictions_key = (
        f'{run_prefix}/'
        f'predictions.csv.gz'
    )

    upload_dataframe_to_s3(
        dataframe=predictions,
        s3_client=s3_client,
        bucket_name=bucket_name,
        object_key=predictions_key
    )

    logger.info(
        'Batch-инференс завершен. '
        'Прогнозов: %d',
        len(predictions)
    )

    logger.info(
        'Период прогноза: %s - %s',
        predictions['date'].min(),
        predictions['date'].max()
    )

    logger.info(
        'Результат сохранен: s3://%s/%s',
        bucket_name,
        predictions_key
    )

    context['ti'].xcom_push(
        key='predictions_s3_key',
        value=predictions_key
    )


def save_predictions_to_postgres(
    postgres_conn_id: str,
    **context
) -> None:
    """
    Сохраняет прогнозы из S3
    в таблицу predictions.
    """

    predictions_key = (
        context['ti']
        .xcom_pull(
            task_ids='run_batch_inference',
            key='predictions_s3_key'
        )
    )

    if not predictions_key:
        raise ValueError(
            'Не получен ключ predictions '
            'из XCom'
        )

    s3_client, bucket_name = (
        get_s3_client_and_bucket()
    )

    predictions = (
        download_dataframe_from_s3(
            s3_client,
            bucket_name,
            predictions_key
        )
    )

    predictions[
        'prediction_timestamp'
    ] = datetime.utcnow()

    predictions = predictions[
        [
            'store',
            'dept',
            'date',
            'predicted_weekly_sales',
            'prediction_timestamp'
        ]
    ].copy()

    hook = PostgresHook(
        postgres_conn_id=postgres_conn_id
    )

    connection = hook.get_conn()

    create_table_sql = f"""
        DROP TABLE IF EXISTS
            {PREDICTIONS_TABLE};

        CREATE TABLE
            {PREDICTIONS_TABLE} (
                store INT NOT NULL,
                dept INT NOT NULL,
                date DATE NOT NULL,
                predicted_weekly_sales
                    DOUBLE PRECISION NOT NULL,
                prediction_timestamp
                    TIMESTAMP NOT NULL
            );
    """

    insert_sql = f"""
        INSERT INTO
            {PREDICTIONS_TABLE} (
                store,
                dept,
                date,
                predicted_weekly_sales,
                prediction_timestamp
            )
        VALUES %s
    """

    rows = list(
        predictions.itertuples(
            index=False,
            name=None
        )
    )

    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    create_table_sql
                )

                execute_values(
                    cursor,
                    insert_sql,
                    rows,
                    page_size=10_000
                )

                cursor.execute(
                    f"""
                        SELECT COUNT(*)
                        FROM {PREDICTIONS_TABLE};
                    """
                )

                saved_rows = (
                    cursor.fetchone()[0]
                )

                cursor.execute(
                    f"""
                        SELECT *
                        FROM {PREDICTIONS_TABLE}
                        ORDER BY date, store, dept
                        LIMIT 5;
                    """
                )

                preview_rows = (
                    cursor.fetchall()
                )

                preview_columns = [
                    description[0]
                    for description
                    in cursor.description
                ]

    finally:
        connection.close()

    preview = pd.DataFrame(
        preview_rows,
        columns=preview_columns
    )

    logger.info(
        'Таблица %s сохранена. Строк: %d',
        PREDICTIONS_TABLE,
        saved_rows
    )

    logger.info(
        'Первые пять строк:\n%s',
        preview.to_string(
            index=False
        )
    )


default_args = {
    'owner': 'artem_melnikov',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(
        minutes=2
    )
}


with DAG(
    dag_id=DAG_ID,
    default_args=default_args,
    description=(
        'Batch-инференс недельных продаж '
        'для проекта Прилавок'
    ),
    schedule='0 20 * * 0',
    start_date=datetime(
        2025,
        1,
        1
    ),
    catchup=False,
    max_active_runs=1,
    tags=[
        'sales',
        'catboost',
        'batch-inference'
    ]
) as dag:

    task_load_data = PythonOperator(
        task_id='load_data_from_postgres',
        python_callable=(
            load_data_from_postgres
        ),
        op_kwargs={
            'postgres_conn_id':
            POSTGRES_CONN_ID
        }
    )

    task_preprocess = PythonOperator(
        task_id='preprocess_features',
        python_callable=preprocess_features,
        op_kwargs={
            'postgres_conn_id':
            POSTGRES_CONN_ID
        }
    )

    task_load_model = PythonOperator(
        task_id='load_model_from_s3',
        python_callable=load_model_from_s3
    )

    task_inference = PythonOperator(
        task_id='run_batch_inference',
        python_callable=run_batch_inference
    )

    task_save_predictions = PythonOperator(
        task_id='save_predictions_to_postgres',
        python_callable=(
            save_predictions_to_postgres
        ),
        op_kwargs={
            'postgres_conn_id':
            POSTGRES_CONN_ID
        }
    )

    task_load_data >> task_preprocess

    [
        task_preprocess,
        task_load_model
    ] >> task_inference

    task_inference >> task_save_predictions