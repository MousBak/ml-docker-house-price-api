# Docker Deployment Notes

Ce projet met l'accent sur le déploiement Docker d'un service ML.

## Build

```bash
docker build -t ml-docker-house-price-api:latest .
```

Le `Dockerfile` utilise deux stages :

- `builder` installe les dépendances dans `/install` ;
- `runtime` copie uniquement l'environnement installé et le code applicatif.

## Run

```bash
docker run --rm -p 8001:8001 --env-file .env.example ml-docker-house-price-api:latest
```

## Compose

```bash
docker compose up --build
```

Les volumes conservent les artefacts générés :

- `models/`
- `reports/`
- `data/processed/`

## Production Improvements

- Publier l'image sur GitHub Container Registry.
- Scanner l'image avec Trivy ou Docker Scout.
- Déployer derrière un reverse proxy.
- Ajouter une authentification API.
- Ajouter un registry modèle externe.
- Séparer le job de training du service d'inférence.

