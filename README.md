# Prédiction du churn client

Projet de machine learning permettant de prédire la probabilité qu'un client résilie son abonnement télécom. Il couvre l'exploration des données, l'entraînement de plusieurs modèles, le suivi des expériences avec MLflow, l'exposition des prédictions via FastAPI et la surveillance des dérives de données avec Evidently.

## Fonctionnalités

- Nettoyage et préparation des données clients
- Comparaison de plusieurs modèles :
  - Régression logistique
  - Random Forest
  - XGBoost
- Suivi des paramètres, métriques et artefacts avec MLflow
- Modèle champion enregistré dans le registre MLflow
- API REST pour les prédictions de churn
- Génération de rapports Evidently sur les dérives de données
- Simulation de nouveaux profils clients
- Tests automatisés et vérification avec Ruff
- Exécution via Docker Compose

## Architecture

```text
.
├── api/
│   ├── main.py          # Application FastAPI
│   └── schema.py        # Schéma Pydantic des données clients
├── src/
│   ├── clean_data.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── tracking.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── load_data.py
│   ├── simulate_customers.py
│   ├── run_training.py
│   └── evidently_monitoring_example.py
├── notebooks/           # Exploration et expérimentation
├── tests/               # Tests unitaires et API
├── mlflow/              # Base SQLite et artefacts MLflow
├── reports/             # Rapports HTML Evidently
├── docker-compose.yaml
├── Dockerfile
├── Dockerfile.monitoring
└── requirements.txt
```

## Prérequis

- Python 3.13
- Docker Desktop avec Compose
- PostgreSQL (optionnel si l'application tourne entièrement avec Docker)

## Installation locale sur Windows

Depuis PowerShell :

```powershell
python -m venv env
.\env\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Utilisation avec Docker

Démarrer PostgreSQL, entraîner le modèle puis lancer l'API :

```powershell
docker compose up --build db db-init model-init
docker compose up --build -d api
```

Préparer les données et générer le rapport de dérive :

```powershell
docker compose --profile monitoring up --build monitoring-init monitoring
```

Pour garder les identifiants hors des sources, copier `.env.example` vers `.env` puis remplacer les valeurs.

Services disponibles :

- API : http://localhost:8000
- Documentation Swagger : http://localhost:8000/docs
- Health check : http://localhost:8000/health



## API

### Vérifier l'état

```powershell
Invoke-RestMethod "http://localhost:8000/health"
```

### Obtenir une prédiction

```powershell
$body = @{
    gender = "Male"
    SeniorCitizen = 0
    Partner = "Yes"
    Dependents = "No"
    tenure = 12
    PhoneService = "Yes"
    MultipleLines = "No"
    InternetService = "DSL"
    OnlineSecurity = "No"
    OnlineBackup = "Yes"
    DeviceProtection = "No"
    TechSupport = "No"
    StreamingTV = "Yes"
    StreamingMovies = "No"
    Contract = "Month-to-month"
    PaperlessBilling = "Yes"
    PaymentMethod = "Electronic check"
    MonthlyCharges = 70.50
    TotalCharges = 850.00
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://localhost:8000/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

Réponse :

```json
{
  "churn_probability": 0.42
}
```

## MLflow

L'API charge le modèle enregistré sous l'URI suivante :

```text
models:/Telco-Churn-XGBoost@champion
```

Pour lancer l'interface MLflow en local :

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --default-artifact-root ./mlflow/mlruns
```

Puis ouvrir http://localhost:5000.

Avant de démarrer l'API, un modèle doit exister dans MLflow avec l'alias `champion` pour le modèle `Telco-Churn-XGBoost`. La fonction `setup_mlflow()` dans `src/tracking.py` initialise la connexion, la base d'expériences et le dossier des artefacts.

## Monitoring Evidently

Le script `src/evidently_monitoring_example.py` compare deux jeux de données stockés dans PostgreSQL :

- `batch = "reference"`
- `batch = "current"`

Les deux lots doivent être présents dans la table `customer_monitoring` d'une base PostgreSQL nommée `evidently_demo`.



Exécuter avec Docker Compose :

```powershell
$env:EVIDENTLY_DATABASE_URL = "postgresql+psycopg://churn:20262027@db:5432/evidently_demo"
docker compose --profile monitoring up --build monitoring
```

Le rapport HTML est généré dans `reports/evidently_demo.html`.

## Tests et qualité

Exécuter les tests :

```powershell
python -m pytest -v
```

Exécuter le contrôle de style :

```powershell
ruff check src api tests
```

Le workflow GitHub Actions `.github/workflows/ci.yaml` installe les dépendances, entraîne et enregistre un modèle réel pour les tests de l'API, exécute les tests, vérifie le code avec Ruff et construit l'image Docker.

## Jeux de données et simulations

- Les données brutes du dataset Telco sont attendues dans `data/raw/telco.csv`.
- `src/load_data.py` charge une table PostgreSQL locale nommée `customers_raw` par défaut.
- `src/simulate_customers.py` peut maintenir une table `customers_simulated` et y ajouter des profils synthétiques pour alimenter des scénarios de dérive.

## Arrêter les services

```powershell
docker compose down
```

