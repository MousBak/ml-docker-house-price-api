# Dockerized House Price Prediction API

Projet Machine Learning Engineer orienté déploiement Docker. L'objectif est de montrer comment empaqueter un modèle ML dans une API REST reproductible, testable et prête à être lancée en local ou sur un serveur.

## Objectif

Une équipe immobilière veut estimer rapidement le prix de vente probable d'un logement à partir de ses caractéristiques principales. Le service expose une API qui retourne :

- le prix estimé en dollars ;
- une fourchette basse/haute simple ;
- une catégorie de prix ;
- la version du modèle utilisé.

## Ce Que Ce Projet Démontre

- Entraînement d'un modèle de régression scikit-learn.
- API FastAPI avec validation Pydantic.
- Image Docker multi-stage.
- Utilisateur non-root dans le conteneur.
- Healthcheck Docker.
- Configuration par variables d'environnement.
- Tests automatisés.
- Smoke test HTTP.
- Docker Compose pour lancer le service.

## Architecture

```mermaid
flowchart LR
    A["Synthetic housing data"] --> B["Training pipeline"]
    B --> C["Model artifact joblib"]
    B --> D["Metrics report JSON"]
    C --> E["FastAPI app"]
    E --> F["Docker image"]
    F --> G["Container on port 8001"]
    G --> H["REST clients"]
```

## Stack Technique

- Python 3.11+
- FastAPI
- Pydantic
- scikit-learn
- pandas / numpy
- joblib
- Docker / Docker Compose
- pytest
- template GitHub Actions dans `docs/github-actions-ci.yml`

## Structure

```text
.
├── src/house_price_api/
├── scripts/
├── tests/
├── docs/
├── data/
├── models/
├── reports/
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── README.md
```

## Installation Locale

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Entraîner le Modèle

```bash
make train
```

Cette commande génère :

- `models/house_price_model.joblib`
- `reports/metrics.json`
- `data/processed/training_data.csv`

## Lancer l'API Localement

```bash
make serve
```

Endpoints utiles :

- Swagger UI : `http://127.0.0.1:8001/docs`
- Health check : `http://127.0.0.1:8001/health`
- Model info : `http://127.0.0.1:8001/model-info`

## Lancer avec Docker

```bash
docker compose up --build
```

Le conteneur entraîne automatiquement le modèle si `models/house_price_model.joblib` n'existe pas encore.

## Exemple de Requête

```bash
curl -X POST "http://127.0.0.1:8001/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "sqft_living": 1850,
    "lot_size_sqft": 4200,
    "bedrooms": 3,
    "bathrooms": 2.0,
    "floors": 2,
    "waterfront": false,
    "condition": 4,
    "grade": 8,
    "year_built": 2004,
    "year_renovated": null,
    "neighborhood_type": "suburban",
    "property_type": "single_family",
    "heating_type": "heat_pump",
    "distance_to_center_km": 13.5,
    "school_rating": 8,
    "median_income_k": 92.0,
    "has_garage": true
  }'
```

Réponse attendue :

```json
{
  "predicted_price_usd": 650000,
  "lower_bound_usd": 575000,
  "upper_bound_usd": 725000,
  "price_band": "mid_market",
  "model_version": "20260531-220000"
}
```

## Tests

```bash
make test
```

Les tests couvrent :

- génération de données ;
- entraînement et sauvegarde du modèle ;
- health check ;
- prédiction simple ;
- prédiction batch ;
- validation des entrées.

## Docker Checklist

Le projet inclut volontairement les éléments qu'un recruteur attend dans un projet Docker sérieux :

- `.dockerignore` pour réduire le contexte de build ;
- build multi-stage ;
- installation des dépendances séparée du code ;
- utilisateur non-root ;
- `HEALTHCHECK` ;
- `docker-compose.yml` ;
- configuration par `.env.example` ;
- commande de smoke test.
- template CI prêt à copier dans `.github/workflows/ci.yml`.

## Limites

Les données sont synthétiques. Le projet sert à démontrer le packaging, le déploiement et la qualité logicielle autour d'un modèle ML. Pour un usage réel, il faudrait ajouter des données de marché validées, du monitoring de drift, une authentification API et une stratégie de retraining.
