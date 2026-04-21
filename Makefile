PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[all,dev]"

bootstrap:
	$(PYTHON) -m nz_battery_dispatch.cli bootstrap-sample-data --config configs/base.yaml

ingest-emi:
	$(PYTHON) -m nz_battery_dispatch.cli ingest-emi --config configs/base.yaml --months-back 3

warehouse:
	$(PYTHON) -m nz_battery_dispatch.cli build-warehouse --config configs/base.yaml

train:
	$(PYTHON) -m nz_battery_dispatch.cli train-forecast --config configs/base.yaml

backtest:
	$(PYTHON) -m nz_battery_dispatch.cli backtest --config configs/base.yaml

monitor:
	$(PYTHON) -m nz_battery_dispatch.cli monitor --config configs/base.yaml

ablate:
	$(PYTHON) -m nz_battery_dispatch.cli ablate --config configs/base.yaml

rolling-retrain:
	$(PYTHON) -m nz_battery_dispatch.cli rolling-retrain --config configs/base.yaml

feature-importance:
	$(PYTHON) -m nz_battery_dispatch.cli feature-importance --config configs/base.yaml

train-dsac:
	$(PYTHON) -m nz_battery_dispatch.cli train-dsac --config configs/base.yaml

backtest-dsac:
	$(PYTHON) -m nz_battery_dispatch.cli backtest-dsac --config configs/base.yaml

dashboard:
	streamlit run src/nz_battery_dispatch/dashboard/app.py

mlflow-ui:
	mlflow ui --backend-store-uri file:./mlruns

api:
	uvicorn nz_battery_dispatch.services.api:app --reload

all: bootstrap warehouse train backtest monitor ablate rolling-retrain feature-importance

test:
	pytest -q

lint:
	ruff check .

.PHONY: install bootstrap ingest-emi warehouse train backtest monitor ablate \
        rolling-retrain feature-importance train-dsac backtest-dsac \
        dashboard mlflow-ui api all test lint
