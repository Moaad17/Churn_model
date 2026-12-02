# Architecture du projet Churn Model

## 1. Objectif

Ce projet est une application de machine learning qui prédit la probabilité de résiliation d’un abonnement client de télécommunications.

Elle couvre quatre responsabilités principales :

1. préparer et nettoyer les données Telco ;
2. entraîner, évaluer, enregistrer et promouvoir un modèle ;
3. exposer la prédiction par une API REST ;
4. détecter les dérives de données avec Evidently.

Le système est construit autour de Python, scikit-learn, XGBoost, MLflow, FastAPI, PostgreSQL et Docker Compose.

## 2. Vue d’ensemble

```mermaid
flowchart LR
    CSV["data/raw/telco.csv"]

    subgraph Training["Entraînement"]
        Clean["Nettoyage"]
        Split["Découpage train/validation/test"]
        Preprocess["Prétraitement"]
        Candidates["Logistic Regression / Random Forest / XGBoost"]
        Select["Sélection sur validation"]
        Cal["Calibration sigmoid"]
        Eval["Évaluation sur test"]
        Clean --> Split
        Split --> Preprocess
        Preprocess --> Candidates
        Candidates --> Select
        Select --> Cal
        Cal --> Eval
    end

    subgraph Registry["MLflow"]
        SQLite["SQLite<br/>mlflow/mlflow.db"]
        Store["Artefacts<br/>mlflow/mlruns"]
        Alias["Alias champion"]
    end

    subgraph Serving["Service d’inférence"]
        API["FastAPI"]
        Schema["Schéma Pydantic"]
    end

    subgraph Data["PostgreSQL"]
        DB["Base churn"]
        Raw["customers_raw"]
        Sim["customers_simulated"]
        MonitorDB["Base evidently_demo"]
        Monitor["customer_monitoring"]
    end

    Reports["reports/evidently_demo.html"]
    User["Client HTTP"]
    Evidently["Evidently"]

    CSV --> Clean
    Eval --> SQLite
    Eval --> Store
    Eval --> Decision["Seuil + comparaison au champion"]
    Decision -->|"si supérieur"| Alias
    CSV --> DB
    DB --> Raw
    Raw --> Sim
    CSV --> MonitorDB
    Sim --> MonitorDB
    MonitorDB --> Monitor
    Monitor --> Evidently
    Evidently --> Reports
    Alias --> API
    Schema --> API
    API -->|"probabilité de churn"| User
```

## 3. Organisation du dépôt

| Répertoire ou fichier | Responsabilité |
|---|---|
| `api/main.py` | Application FastAPI, chargement du modèle et endpoints HTTP |
| `api/schema.py` | Validation des profils clients reçus par l’API |
| `src/clean_data.py` | Suppression des doublons, conversions de types et valeurs manquantes |
| `src/preprocessing.py` | Standardisation numérique et encodage one-hot catégoriel |
| `src/train.py` | Configuration des modèles candidats |
| `src/run_training.py` | Sélection sur validation, comparaison au champion sur test et promotion |
| `src/tracking.py` | Configuration MLflow et journalisation des métriques |
| `src/evaluate.py` | Calcul des mesures d’évaluation |
| `src/predict.py` | Chargement du modèle MLflow et création de prédictions |
| `src/load_data.py` | Lecture de données depuis PostgreSQL |
| `src/load_csv_to_postgres.py` | Chargement du CSV dans `customers_raw` |
| `src/simulate_customers.py` | Mise à jour et génération de profils synthétiques |
| `src/prepare_monitoring_data.py` | Référence d’entraînement et lot courant simulé |
| `src/evidently_monitoring_example.py` | Calcul de dérive et génération du rapport HTML |
| `src/run_pipeline.py` | Point d’entrée combinant entraînement, simulation et rapport |
| `src/config.py` | Construction centralisée des URLs PostgreSQL |
| `notebooks/` | Exploration, expérimentation et suivi interactif |
| `tests/` | Tests unitaires, de pipeline, de données, d’API et de simulation |
| `mlflow/` | Métadonnées SQLite et artefacts MLflow |
| `reports/` | Rapports Evidently générés |
| `docker-compose.yaml` | Orchestration locale des services |

## 4. Modèle de données

### 4.1 Jeu de données source

Le fichier `data/raw/telco.csv` fournit les données d’entraînement et les profils de référence.

Principales familles de caractéristiques :

- identité et démographie : `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents` ;
- durée et facturation : `tenure`, `MonthlyCharges`, `TotalCharges` ;
- services téléphoniques et internet : `PhoneService`, `MultipleLines`, `InternetService` ;
- options internet : sécurité, sauvegarde, protection, assistance, télévision et streaming ;
- contrat : `Contract`, `PaperlessBilling`, `PaymentMethod` ;
- cible : `Churn`, avec les valeurs `Yes` ou `No`.

### 4.2 Tables PostgreSQL

Base `churn` :

- `customers_raw` : copie du dataset brut chargée depuis le CSV ;
- `customers_simulated` : copie initialisée depuis `customers_raw`, puis enrichie avec des clients actifs mis à jour et des profils synthétiques.

Base `evidently_demo` :

- `customer_monitoring` : données d’entraînement nettoyées comparées aux clients simulés ;
  - `batch = "reference"` ;
  - `batch = "current"`.

La création de `evidently_demo` est réalisée par `docker/initdb/01-create-evidently-db.sql`.

## 5. Flux d’entraînement

```mermaid
sequenceDiagram
    participant Entrée as CSV Telco
    participant Pipeline as run_training
    participant Clean as Nettoyage
    participant ML as Scikit-learn/XGBoost
    participant MLflow as MLflow

    Entrée->>Pipeline: lecture du CSV
    Pipeline->>Clean: suppression des doublons<br/>conversion des types<br/>remplacement des NA
    Clean->>ML: DataFrame nettoyé
    ML->>ML: split stratifié 60/20/20
    ML->>ML: standardisation + one-hot encoding
    ML->>ML: entraînement des trois candidats
    ML->>ML: sélection sur ROC-AUC validation
    ML->>ML: calibration sigmoid avec validation croisée 5
    ML->>ML: évaluation du candidat et du champion sur le même test
    alt ROC-AUC < 0.70 ou candidat inférieur/égal au champion
        ML-->>Pipeline: candidat enregistré sans promotion
    else ROC-AUC >= 0.70 et supérieur au champion
        ML->>MLflow: enregistrement de l’artefact et alias champion
    end
```

Le modèle sélectionné est un pipeline scikit-learn contenant :

1. un `ColumnTransformer` ;
2. un standardiseur pour `tenure`, `MonthlyCharges` et `TotalCharges` ;
3. un `OneHotEncoder` pour les caractéristiques catégorielles ;
4. le classifieur sélectionné : `LogisticRegression`, `RandomForestClassifier` ou `XGBClassifier` ;
5. une calibration de probabilités avec `CalibratedClassifierCV`.

Logistic Regression, Random Forest et XGBoost sont tous évalués par le flux principal. La validation sert au choix du candidat ; le jeu de test reste réservé à l’évaluation finale et à la comparaison équitable avec le champion. Le candidat doit aussi atteindre ROC-AUC 0,70. Le nouveau registre s’appelle `Telco-Churn` ; l’ancien nom `Telco-Churn-XGBoost` reste pris en charge pour lire un champion déjà enregistré.

Les métriques suivies sont : ROC-AUC, accuracy, précision, rappel, F1-score, log loss et Brier score.

## 6. Registre MLflow

MLflow utilise :

- une base SQLite : `mlflow/mlflow.db` ;
- des artefacts locaux : `mlflow/mlruns` ;
- l’expérience : `Telco-Churn-Classification`.

Le modèle principal porte le nom `Telco-Churn` et est enregistré avec une signature MLflow. L’URI de prédiction par défaut est :

```text
models:/Telco-Churn@champion
```

La promotion utilise l’alias `champion` plutôt qu’un numéro de version codé en dur. Elle requiert ROC-AUC >= `0.70` et un ROC-AUC supérieur à celui du champion sur le même test.

## 7. API d’inférence

### 7.1 Architecture applicative

FastAPI charge le modèle au démarrage du processus. Pydantic valide les champs HTTP avant toute prédiction. Si le modèle n’est pas disponible ou ne peut pas être chargé, les endpoints applicatifs retournent une erreur `503`.

```mermaid
flowchart LR
    Client["Client HTTP"] --> FastAPI["FastAPI"]
    FastAPI --> Pydantic["CustomerInput"]
    Pydantic --> Frame["Pandas DataFrame"]
    Frame --> Model["Modèle champion chargé"]
    Model --> Probability["probabilité classe 1"]
    Probability --> JSON["JSON HTTP"]
    JSON --> Log["prediction_logs<br/>SQLite"]
```

### 7.2 Endpoints

| Méthode | Route | Entrée | Sortie |
|---|---|---|---|
| `GET` | `/health` | aucune | état du modèle et URI utilisée |
| `POST` | `/predict` | objet `CustomerInput` | probabilité arrondie à quatre décimales |
| `POST` | `/reload` | aucune | recharge l’alias champion sans remplacer le modèle actif si le chargement échoue |

Exemple de sortie :

```json
{
  "churn_probability": 0.42
}
```

Une entrée invalide est rejetée avec une erreur HTTP `422`. Une erreur interne du modèle produit une erreur HTTP `500`.

## 8. Monitoring des dérives

Le service de monitoring exécute un scénario complet :

1. `customers_simulated` est mis à jour avec des changements de services, contrats et profils synthétiques ;
2. les données d’entraînement nettoyées deviennent la référence, et `customers_simulated` le lot courant ;
3. Evidently produit `DataDriftPreset` ;
4. le rapport HTML est enregistré dans `reports/evidently_demo.html` ;
5. si une dérive est détectée, le pipeline réentraîne et compare un candidat au champion ;
6. après promotion, le pipeline appelle `/reload` sur l’API.

Une alerte est affichée lorsque la proportion de colonnes dérivantes atteint le seuil configuré par Evidently. Sans dérive, le pipeline ne réentraîne pas le modèle.

La simulation peut aussi maintenir une table PostgreSQL `customers_simulated` :

- les clients actifs sont progressivement mis à jour ;
- les contrats et options internet peuvent changer ;
- les factures mensuelles sont ajustées ;
- jusqu’à 20 nouveaux profils peuvent être insérés par exécution ;
- les identifiants synthétiques sont préfixés par `SIM-`.

## 9. Architecture Docker

```mermaid
flowchart TB
    Compose["Docker Compose"]

    Compose --> DB["db<br/>PostgreSQL 16"]
    Compose --> DBInit["db-init"]
    Compose --> ModelInit["model-init"]
    Compose --> API["api"]
    Compose --> Monitor["monitoring<br/>profil optionnel"]

    DBInit -->|"customers_raw"| DB
    DBInit -->|"attend db healthy"| DB
    ModelInit -->|"lit le CSV"| DBInit
    ModelInit -->|"écrit mlflow.db + artefacts"| Volume["volume/bind ./mlflow"]
    API -->|"charge le champion"| Volume
    API -->|"attend model-init terminé"| ModelInit
    Monitor -->|"simule et prépare les lots"| DB
    Monitor -->|"lit reference/current"| DB
    Monitor -->|"réentraîne et promeut si dérive"| Volume
    Monitor -->|"POST /reload après promotion"| API
    Monitor -->|"écrit HTML"| ReportVolume["bind ./reports"]
```

Services principaux :

- `db` : PostgreSQL persistant avec volume `churn_model_pgdata` ;
- `db-init` : charge `telco.csv` dans `customers_raw` ;
- `model-init` : entraîne puis promeut le modèle ;
- `api` : FastAPI sur le port `8000` ;
- `monitoring` : simule les données, génère le rapport, puis réentraîne/promeut/recharge en cas de dérive ; appartient au profil Compose `monitoring`.

Deux images Docker sont utilisées :

- `Dockerfile` pour les services API, chargement de données, simulation, entraînement et préparation du monitoring ;
- `Dockerfile.monitoring` pour le scénario simulé complet de monitoring, réentraînement et rechargement.

Les identifiants PostgreSQL peuvent être surchargés par des variables d’environnement ou un fichier `.env`.

## 10. Configuration

Variables principales :

| Variable | Usage |
|---|---|
| `DB_HOST` | hôte PostgreSQL |
| `DB_PORT` | port PostgreSQL |
| `DB_USER` | utilisateur PostgreSQL |
| `DB_PASSWORD` | mot de passe PostgreSQL |
| `DB_PASSWORD` / `DATABASE_URL` | URL ou composants de connexion PostgreSQL |
| `MLFLOW_TRACKING_URI` | emplacement du suivi MLflow |
| `MODEL_URI` | modèle chargé par l’API |
| `EVIDENTLY_DATABASE_URL` | URL PostgreSQL utilisée par Evidently |

La valeur locale par défaut de MLflow dans l’application utilise `mlflow/mlflow.db`. Le comportement Docker monte le dossier `./mlflow` dans le conteneur afin de partager le registre et ses artefacts avec l’API.

## 11. Qualité et automatisation

Le pipeline GitHub Actions `.github/workflows/ci.yaml` s’exécute sur les branches `main` pour les pushes et pull requests.

Il effectue, dans l’ordre :

1. installation de Python 3.13 et des dépendances ;
2. entraînement d’un modèle réel via `src.run_training` ;
3. exécution de pytest ;
4. contrôle du code avec Ruff ;
5. construction de l’image Docker API.

Le Docker job dépend du job de tests : une image n’est construite que si les validations précédentes réussissent.

## 12. Démarrage des dépendances

Flux recommandé :

```text
db
 └── db-init
      └── model-init
           └── api
```

Les healthchecks Docker empêchent l’API de démarrer tant que PostgreSQL n’est pas prêt. Les dépendances Compose garantissent également que le chargement des données précède l’entraînement et que l’entraînement précède l’API.

## 13. Fiabilité, sécurité et limites

### Points forts actuels

- séparation entre entraînement, stockage de modèle et service HTTP ;
- validation stricte des données d’API avec `extra = forbid` ;
- calibration des probabilités ;
- seuil de qualité minimal avant promotion ;
- reproductibilité des tests via CI ;
- isolation des bases PostgreSQL et profil optionnel pour le monitoring.

### Risques et limites

- MLflow est configuré avec un stockage SQLite local et des artefacts sur disque, adapté au développement mais pas à une infrastructure distribuée ;
- les volumes MLflow doivent être sauvegardés pour conserver le registre ;
- l’API charge le modèle au démarrage et le scénario appelle `/reload` après une promotion ;
- aucune authentification, aucun rate limiting et aucun TLS ne sont configurés pour l’API ;
- les identifiants PostgreSQL disposent de valeurs locales par défaut ; ils doivent être remplacés en environnement partagé ;
- la dérive compare le jeu d’entraînement à des données synthétiques simulées, et non à des observations de production ;
- les journaux de prédiction SQLite contiennent les caractéristiques reçues ; leur conservation et leur accès doivent être encadrés avant tout usage en production ;
- le stockage du modèle, les volumes Docker et les rapports ne sont pas centralisés ;
- la concurrence, le scaling horizontal et les mises à jour sans interruption ne sont pas encore adressés.

## 14. Évolutions possibles

Une évolution vers la production pourrait inclure :

- stockage PostgreSQL partagé ou objet storage pour MLflow ;
- authentification de l’API et secrets externalisés ;
- collecte sécurisée des prédictions et des caractéristiques réelles ;
- monitoring planifié et persistance des résultats Evidently ;
- orchestration des tâches avec Airflow ;
- observabilité : métriques Prometheus, logs structurés et traçage ;
- tests de charge, sécurité et compatibilité des modèles ;
- promotion automatisée selon plusieurs métriques, pas uniquement ROC-AUC ;
- séparation stricte des environnements développement, recette et production.
