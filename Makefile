.PHONY: install train serve test smoke docker-build docker-run docker-up clean

export PYTHONPATH := src

install:
	pip install -r requirements-dev.txt

train:
	python scripts/train_model.py

serve:
	uvicorn house_price_api.main:app --host 0.0.0.0 --port 8001 --reload

test:
	pytest

smoke:
	python scripts/smoke_test.py

docker-build:
	docker build -t ml-docker-house-price-api:latest .

docker-run:
	docker run --rm -p 8001:8001 --env-file .env.example ml-docker-house-price-api:latest

docker-up:
	docker compose up --build

clean:
	rm -rf .pytest_cache __pycache__ src/house_price_api/__pycache__ tests/__pycache__
	rm -f models/*.joblib reports/*.json data/processed/*.csv

