# Prédiction du churn client

Projet de machine learning permettant de prédire la probabilité qu'un client résilie son abonnement télécom. Il couvre l'exploration des données, la sélection automatique d'un modèle, le suivi des expériences avec MLflow, l'exposition des prédictions via FastAPI et la surveillance des dérives de données avec Evidently.

## Fonctionnalités

- Nettoyage et préparation des données clients
- Sélection de modèle sur un jeu de validation séparé :
  - Régression logistique
  - Random Forest
  - XGBoost
- Promotion uniquement si le candidat atteint ROC-AUC 0,70 et dépasse le champion sur le même jeu de test
- Suivi des paramètres, métriques et artefacts avec MLflow
- Modèle champion enregistré dans le registre MLflow
- API REST pour les prédictions de churn, avec journalisation et rechargement du champion
- Comparaison de la référence d'entraînement avec les données simulées, réentraînement si une dérive est détectée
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

Simuler l'évolution des clients, comparer les données à la référence et réentraîner/promouvoir/recharger l'API si une dérive est détectée :

```powershell
docker compose --profile monitoring up --build monitoring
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
  "churn_probability": 0.42,
  "prediction_id": 123
}
```

Chaque prédiction est enregistrée dans la table SQLite `prediction_logs` de `mlflow/mlflow.db`. Elle contient l'heure, l'URI du modèle, les caractéristiques reçues et la probabilité calculée.

### Recharger le champion après promotion

L'API charge le champion au démarrage. Après une promotion, le scénario de monitoring appelle automatiquement :

```powershell
Invoke-RestMethod "http://localhost:8000/reload" -Method Post
```

Le rechargement conserve le modèle précédent si le nouveau modèle ne peut pas être chargé.

## MLflow

L'API charge le modèle enregistré sous l'URI suivante :

```text
models:/Telco-Churn@champion
```

Pour lancer l'interface MLflow en local :

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --default-artifact-root ./mlflow/mlruns
```

Puis ouvrir http://localhost:5000.

Avant de démarrer l'API, un modèle doit exister dans MLflow avec l'alias `champion` pour le modèle `Telco-Churn`. La fonction `setup_mlflow()` dans `src/tracking.py` initialise la connexion, la base d'expériences et le dossier des artefacts. Les installations existantes conservent une compatibilité de lecture avec l'ancien registre `Telco-Churn-XGBoost`.

## Monitoring Evidently

Le scénario `src.run_pipeline` simule les clients actifs dans `customers_simulated`, puis le script `src/evidently_monitoring_example.py` compare :

- les données d'entraînement nettoyées depuis `data/raw/telco.csv` ;
- le lot courant issu de `customers_simulated`.

La comparaison est enregistrée dans `customer_monitoring` de la base `evidently_demo`. Une dérive détectée déclenche un nouvel entraînement. Le modèle sélectionné est promu uniquement s'il passe le seuil ROC-AUC et surpasse le champion sur le jeu de test ; l'API est ensuite rechargée.



Exécuter le scénario complet avec Docker Compose :

```powershell
docker compose --profile monitoring up --build monitoring
```

Le rapport HTML est généré dans `reports/evidently_demo.html`. Le service `monitoring` attend que l'API soit saine, utilise la base MLflow partagée et appelle `/reload` après une promotion.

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

