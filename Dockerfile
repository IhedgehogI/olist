FROM python:3.11-slim-bookworm AS service
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl unzip ocl-icd-libopencl1 && rm -rf /var/lib/apt/lists/* && mkdir -p /etc/OpenCL/vendors && echo libnvidia-opencl.so.1 >/etc/OpenCL/vendors/nvidia.icd
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn","shop.api:app","--host","0.0.0.0","--port","8000"]
FROM service AS gpu
RUN pip install --no-cache-dir -c requirements.lock torch==2.6.0
FROM gpu AS batch
ENV DBT_SEND_ANONYMOUS_USAGE_STATS=false FEAST_USAGE=False AIRFLOW_HOME=/app/data/airflow AIRFLOW__CORE__DAGS_FOLDER=/app/dags AIRFLOW__CORE__LOAD_EXAMPLES=False AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=False AIRFLOW__CORE__EXECUTOR=SequentialExecutor NVIDIA_DRIVER_CAPABILITIES=compute,utility DO_NOT_TRACK=1
RUN pip install --no-cache-dir -r requirements.lock
RUN python -m venv /opt/dbt && /opt/dbt/bin/pip install --no-cache-dir dbt-clickhouse==1.9.2 && python -m venv /opt/feast && /opt/feast/bin/pip install --no-cache-dir 'feast[redis]==0.47.0'
RUN python -m venv /opt/airflow && /opt/airflow/bin/pip install --no-cache-dir apache-airflow==2.10.5 --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt
ENV PATH="/usr/local/bin:/opt/airflow/bin:$PATH"
CMD ["/opt/airflow/bin/airflow","standalone"]
