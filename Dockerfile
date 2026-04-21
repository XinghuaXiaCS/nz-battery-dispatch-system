FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.txt README.md /app/
COPY src /app/src
COPY configs /app/configs
COPY sql /app/sql
COPY docs /app/docs
COPY data /app/data

RUN pip install --no-cache-dir -r requirements.txt && pip install -e .

EXPOSE 8000

CMD ["uvicorn", "nz_battery_dispatch.services.api:app", "--host", "0.0.0.0", "--port", "8000"]
