# Design Document: MLOps Pipeline

## Overview

The MLOps Pipeline is a production-ready machine learning operations system that provides end-to-end workflow automation from data preprocessing through model deployment and serving. The system is built on modern MLOps principles with clear separation of concerns, containerization, and declarative infrastructure management.

The architecture consists of five main subsystems:
1. **ML Pipeline Components** - Data preprocessing, model training, and prediction services
2. **MLflow Integration** - Experiment tracking, model registry, and artifact management
3. **API Service Layer** - FastAPI-based REST endpoints for model serving
4. **Deployment Infrastructure** - Docker Desktop containerization, Minikube Kubernetes cluster, and Helm-based deployment
5. **Automation Layer** - CI/CD pipelines and Terraform-based infrastructure provisioning

The system is designed for local development and testing using Docker Desktop and Minikube, with patterns that extend to production cloud deployments.

## Architecture

### System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         Developer Workflow                       │
├─────────────────────────────────────────────────────────────────┤
│  Jupyter Notebooks  →  Data Exploration & Prototyping           │
│  Git Repository     →  Version Control & CI/CD Trigger          │
└─────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────┐
│                      CI/CD Pipeline (GitHub Actions)             │
├─────────────────────────────────────────────────────────────────┤
│  1. Run Tests  →  2. Train Model  →  3. Build Image  →  4. Deploy│
└─────────────────────────────────────────────────────────────────┘
                                  ↓
┌──────────────────────┐    ┌──────────────────────┐
│   ML Pipeline        │    │   MLflow Server      │
│   (Local/Container)  │◄──►│   (Container)        │
├──────────────────────┤    ├──────────────────────┤
│ • preprocess.py      │    │ • Tracking UI        │
│ • train.py           │    │ • Model Registry     │
│ • model.py           │    │ • Artifact Store     │
│ • predict.py         │    │ • Backend Store      │
└──────────────────────┘    └──────────────────────┘
         ↓                           ↓
         └───────────┬───────────────┘
                     ↓
         ┌──────────────────────┐
         │   AWS S3 Bucket      │
         │   (Artifact Store)   │
         └──────────────────────┘
                     ↑
         ┌───────────┴───────────┐
         ↓                       ↓
┌──────────────────────┐    ┌──────────────────────┐
│   Model API          │    │   Terraform          │
│   (FastAPI)          │    │   (Infrastructure)   │
├──────────────────────┤    ├──────────────────────┤
│ • /predict endpoint  │    │ • S3 Buckets         │
│ • /health endpoint   │    │ • IAM Roles          │
│ • /docs (OpenAPI)    │    │ • Policies           │
└──────────────────────┘    └──────────────────────┘
         ↓
┌─────────────────────────────────────────────────────────────────┐
│              Minikube Kubernetes Cluster                         │
├─────────────────────────────────────────────────────────────────┤
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐   │
│  │  Deployment    │  │    Service     │  │    Ingress     │   │
│  │  (Helm Chart)  │  │  (ClusterIP)   │  │  (External)    │   │
│  └────────────────┘  └────────────────┘  └────────────────┘   │
│                                                                  │
│  ┌────────────────────────────────────────────────────────┐   │
│  │         GitOps Configuration (Kustomize)                │   │
│  │  • Base manifests  • Environment overlays              │   │
│  └────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### Component Interaction Flow

**Training Flow:**
1. Developer commits code → GitHub Actions triggers
2. CI/CD runs tests → Executes train.py
3. train.py loads data via preprocess.py
4. Training logs metrics/params to MLflow Server
5. Model artifacts saved to S3 via MLflow
6. Model registered in MLflow Model Registry

**Prediction Flow:**
1. Client sends POST request to /predict endpoint
2. Ingress routes to Service → Pod
3. FastAPI app validates input schema
4. predict.py loads model from MLflow Registry (cached)
5. Input preprocessed using same pipeline as training
6. Model generates predictions
7. Response returned as JSON

**Deployment Flow:**
1. CI/CD builds Docker image with Docker Desktop
2. Image pushed to container registry
3. Helm chart updated with new image tag
4. Kustomize applies configuration to Minikube
5. Kubernetes performs rolling update
6. Health checks verify deployment success

## Components and Interfaces

### 1. Data Preprocessing Component (preprocess.py)

**Purpose:** Validate, clean, and transform raw data for model training and prediction.

**Interface:**
```python
def load_data(file_path: str) -> pd.DataFrame:
    """Load raw CSV data from file path."""
    
def validate_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate data schema and quality. Returns (is_valid, error_messages)."""
    
def handle_missing_values(df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
    """Handle missing values using specified strategy (mean, median, drop)."""
    
def transform_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering transformations."""
    
def preprocess_pipeline(file_path: str) -> pd.DataFrame:
    """Complete preprocessing pipeline from raw data to model-ready data."""
```

**Dependencies:**
- pandas for data manipulation
- numpy for numerical operations
- scikit-learn for preprocessing utilities

**Error Handling:**
- Raises `ValueError` for invalid file paths
- Raises `DataValidationError` for schema mismatches
- Logs warnings for data quality issues

### 2. Model Component (model.py)

**Purpose:** Define model architecture and provide model creation interface.

**Interface:**
```python
class MLModel:
    """Base model class with training and prediction interface."""
    
    def __init__(self, hyperparameters: Dict[str, Any]):
        """Initialize model with hyperparameters."""
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the model on provided data."""
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions for input data."""
        
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate model and return metrics dictionary."""
        
def create_model(model_type: str, hyperparameters: Dict[str, Any]) -> MLModel:
    """Factory function to create model instances."""
```

**Supported Model Types:**
- Logistic Regression
- Random Forest
- Gradient Boosting
- Neural Network (optional)

### 3. Training Component (train.py)

**Purpose:** Orchestrate model training with MLflow tracking.

**Interface:**
```python
def setup_mlflow(tracking_uri: str, experiment_name: str) -> None:
    """Configure MLflow tracking server and experiment."""
    
def train_model(
    data_path: str,
    model_type: str,
    hyperparameters: Dict[str, Any],
    experiment_name: str
) -> str:
    """
    Train model and log to MLflow.
    Returns: MLflow run_id
    """
    
def log_metrics(metrics: Dict[str, float]) -> None:
    """Log evaluation metrics to current MLflow run."""
    
def log_artifacts(artifact_paths: List[str]) -> None:
    """Log artifact files to current MLflow run."""
    
def register_model(model_name: str, run_id: str) -> str:
    """Register trained model in MLflow Model Registry. Returns version."""
```

**MLflow Integration:**
- Logs hyperparameters: learning_rate, n_estimators, max_depth, etc.
- Logs metrics: accuracy, precision, recall, f1_score, auc
- Logs artifacts: confusion_matrix.png, feature_importance.csv, model.pkl
- Tags runs with: model_type, data_version, git_commit

### 4. Prediction Component (predict.py)

**Purpose:** Load models and generate predictions.

**Interface:**
```python
class ModelPredictor:
    """Handles model loading and prediction generation."""
    
    def __init__(self, model_name: str, model_stage: str = 'Production'):
        """Initialize predictor with model from registry."""
        
    def load_model(self) -> None:
        """Load model from MLflow Model Registry."""
        
    def preprocess_input(self, raw_input: Dict[str, Any]) -> np.ndarray:
        """Preprocess raw input using training pipeline."""
        
    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate prediction and return formatted result."""
        
    def predict_batch(self, input_batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate predictions for batch of inputs."""
```

**Model Loading Strategy:**
- Cache loaded model in memory
- Reload on model version change
- Support hot-swapping for zero-downtime updates

### 5. FastAPI Application (api/app.py)

**Purpose:** Expose REST API for model predictions.

**Endpoints:**

```python
@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """
    Health check endpoint.
    Returns: {
        "status": "healthy",
        "model_name": str,
        "model_version": str,
        "model_stage": str
    }
    """

@app.post("/predict")
async def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Prediction endpoint.
    Request: {
        "features": Dict[str, Any],
        "return_probabilities": bool (optional)
    }
    Response: {
        "prediction": Any,
        "probabilities": Dict[str, float] (optional),
        "model_version": str
    }
    """

@app.get("/docs")
async def docs():
    """OpenAPI documentation (auto-generated by FastAPI)."""
```

**Request Validation:**
- Pydantic models for request/response schemas
- Automatic validation and error messages
- Type coercion and default values

**Error Responses:**
- 400 Bad Request: Invalid input schema
- 500 Internal Server Error: Model loading or prediction failure
- 503 Service Unavailable: Model not loaded

### 6. MLflow Server

**Purpose:** Provide experiment tracking and model registry services.

**Configuration:**
```bash
# mlflow_server.sh
mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --default-artifact-root s3://mlops-artifacts/ \
    --host 0.0.0.0 \
    --port 5000
```

**Endpoints Used:**
- `/api/2.0/mlflow/experiments/*` - Experiment management
- `/api/2.0/mlflow/runs/*` - Run tracking
- `/api/2.0/mlflow/model-versions/*` - Model registry
- UI at `http://localhost:5000`

### 7. Docker Containers

**Model API Dockerfile:**
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/

ENV MLFLOW_TRACKING_URI=http://mlflow:5000
ENV MODEL_NAME=ml-model
ENV MODEL_STAGE=Production

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

**MLflow Dockerfile:**
```dockerfile
FROM python:3.9-slim

RUN pip install mlflow boto3 psycopg2-binary

COPY mlflow_server.sh /mlflow_server.sh
RUN chmod +x /mlflow_server.sh

EXPOSE 5000

CMD ["/mlflow_server.sh"]
```

### 8. Kubernetes Resources (Helm Charts)

**Deployment:**
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ .Values.name }}
spec:
  replicas: {{ .Values.replicaCount }}
  selector:
    matchLabels:
      app: {{ .Values.name }}
  template:
    metadata:
      labels:
        app: {{ .Values.name }}
    spec:
      containers:
      - name: model-api
        image: {{ .Values.image.repository }}:{{ .Values.image.tag }}
        ports:
        - containerPort: 8000
        env:
        - name: MLFLOW_TRACKING_URI
          value: {{ .Values.mlflow.trackingUri }}
        - name: MODEL_NAME
          value: {{ .Values.model.name }}
        resources:
          limits:
            cpu: {{ .Values.resources.limits.cpu }}
            memory: {{ .Values.resources.limits.memory }}
          requests:
            cpu: {{ .Values.resources.requests.cpu }}
            memory: {{ .Values.resources.requests.memory }}
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 5
```

**Service:**
```yaml
apiVersion: v1
kind: Service
metadata:
  name: {{ .Values.name }}
spec:
  type: ClusterIP
  ports:
  - port: 80
    targetPort: 8000
    protocol: TCP
  selector:
    app: {{ .Values.name }}
```

**Ingress:**
```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: {{ .Values.name }}
  annotations:
    nginx.ingress.kubernetes.io/rewrite-target: /
spec:
  rules:
  - host: {{ .Values.ingress.host }}
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: {{ .Values.name }}
            port:
              number: 80
```

### 9. GitOps Configuration (Kustomize)

**Base Configuration:**
```yaml
# gitops/model-api/base/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization

resources:
  - deployment.yaml
  - service.yaml
  - ingress.yaml

commonLabels:
  app: model-api
  managed-by: kustomize
```

**Environment Overlays:**
```yaml
# gitops/model-api/overlays/production/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization

bases:
  - ../../base

replicas:
  - name: model-api
    count: 3

images:
  - name: model-api
    newTag: v1.0.0
```

### 10. CI/CD Pipeline (GitHub Actions)

**Workflow Structure:**
```yaml
name: MLOps Pipeline

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run tests
        run: pytest tests/ --cov=src --cov-report=xml
      
  train:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - name: Train model
        run: python src/train.py --data data/raw.csv
      - name: Log to MLflow
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
        run: echo "Model training complete"
  
  build:
    needs: train
    runs-on: ubuntu-latest
    steps:
      - name: Build Docker image
        run: docker build -t model-api:${{ github.sha }} -f api/Dockerfile .
      - name: Push to registry
        run: docker push model-api:${{ github.sha }}
  
  deploy:
    needs: build
    runs-on: ubuntu-latest
    steps:
      - name: Update Kubernetes
        run: |
          kubectl set image deployment/model-api \
            model-api=model-api:${{ github.sha }}
```

### 11. Terraform Infrastructure

**S3 Bucket for Artifacts:**
```hcl
resource "aws_s3_bucket" "mlflow_artifacts" {
  bucket = "mlops-artifacts-${var.environment}"
  
  versioning {
    enabled = true
  }
  
  lifecycle_rule {
    enabled = true
    
    transition {
      days          = 30
      storage_class = "STANDARD_IA"
    }
    
    transition {
      days          = 90
      storage_class = "GLACIER"
    }
  }
  
  tags = {
    Name        = "MLflow Artifacts"
    Environment = var.environment
    ManagedBy   = "Terraform"
  }
}
```

**IAM Role for Services:**
```hcl
resource "aws_iam_role" "mlflow_role" {
  name = "mlflow-service-role"
  
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = {
        Service = "ec2.amazonaws.com"
      }
    }]
  })
}

resource "aws_iam_role_policy" "mlflow_s3_policy" {
  name = "mlflow-s3-access"
  role = aws_iam_role.mlflow_role.id
  
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = [
        "s3:GetObject",
        "s3:PutObject",
        "s3:ListBucket"
      ]
      Resource = [
        aws_s3_bucket.mlflow_artifacts.arn,
        "${aws_s3_bucket.mlflow_artifacts.arn}/*"
      ]
    }]
  })
}
```

## Data Models

### 1. Training Data Schema

```python
from pydantic import BaseModel, Field
from typing import List, Optional

class TrainingDataRow(BaseModel):
    """Schema for a single row of training data."""
    feature_1: float = Field(..., description="First feature")
    feature_2: float = Field(..., description="Second feature")
    feature_3: Optional[float] = Field(None, description="Optional third feature")
    target: int = Field(..., ge=0, le=1, description="Binary target variable")
    
class TrainingDataset(BaseModel):
    """Schema for complete training dataset."""
    data: List[TrainingDataRow]
    version: str = Field(..., description="Dataset version identifier")
    created_at: str = Field(..., description="ISO 8601 timestamp")
```

### 2. Model Metadata

```python
class ModelMetadata(BaseModel):
    """Metadata for a trained model."""
    model_name: str
    model_version: str
    model_stage: str  # 'Staging', 'Production', 'Archived'
    run_id: str
    created_at: str
    hyperparameters: Dict[str, Any]
    metrics: Dict[str, float]
    tags: Dict[str, str]
```

### 3. Prediction Request/Response

```python
class PredictionRequest(BaseModel):
    """Request schema for prediction endpoint."""
    features: Dict[str, float] = Field(..., description="Feature values")
    return_probabilities: bool = Field(False, description="Return class probabilities")
    
    class Config:
        schema_extra = {
            "example": {
                "features": {
                    "feature_1": 1.5,
                    "feature_2": 2.3,
                    "feature_3": 0.8
                },
                "return_probabilities": True
            }
        }

class PredictionResponse(BaseModel):
    """Response schema for prediction endpoint."""
    prediction: int = Field(..., description="Predicted class")
    probabilities: Optional[Dict[str, float]] = Field(None, description="Class probabilities")
    model_version: str = Field(..., description="Model version used")
    prediction_id: str = Field(..., description="Unique prediction identifier")
    timestamp: str = Field(..., description="ISO 8601 timestamp")
```

### 4. Health Check Response

```python
class HealthResponse(BaseModel):
    """Response schema for health endpoint."""
    status: str = Field(..., description="Service status: 'healthy' or 'unhealthy'")
    model_name: str
    model_version: str
    model_stage: str
    model_loaded: bool
    uptime_seconds: float
    timestamp: str
```

### 5. MLflow Experiment Structure

```python
class MLflowExperiment(BaseModel):
    """Structure of an MLflow experiment."""
    experiment_id: str
    experiment_name: str
    artifact_location: str
    lifecycle_stage: str
    tags: Dict[str, str]

class MLflowRun(BaseModel):
    """Structure of an MLflow run."""
    run_id: str
    experiment_id: str
    status: str  # 'RUNNING', 'FINISHED', 'FAILED'
    start_time: int  # Unix timestamp
    end_time: Optional[int]
    params: Dict[str, str]
    metrics: Dict[str, float]
    tags: Dict[str, str]
    artifacts: List[str]
```

### 6. Configuration Models

```python
class MLflowConfig(BaseModel):
    """MLflow configuration."""
    tracking_uri: str = Field(default="http://localhost:5000")
    experiment_name: str = Field(default="ml-experiment")
    artifact_location: str = Field(default="s3://mlops-artifacts/")
    
class ModelConfig(BaseModel):
    """Model configuration."""
    model_name: str = Field(default="ml-model")
    model_type: str = Field(default="random_forest")
    model_stage: str = Field(default="Production")
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    
class APIConfig(BaseModel):
    """API service configuration."""
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    reload: bool = Field(default=False)
    log_level: str = Field(default="info")
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*


### Property 1: Data Loading Validation
*For any* CSV file with the expected schema, the Preprocessing_Service should successfully load and validate the data structure without errors.
**Validates: Requirements 1.1**

### Property 2: Missing Value Handling
*For any* dataset with missing values and any configured strategy (mean, median, drop), the Preprocessing_Service should apply the strategy consistently such that the output contains no missing values (for mean/median) or fewer rows (for drop).
**Validates: Requirements 1.2**

### Property 3: Invalid Data Type Error Messages
*For any* input data with invalid data types, the Preprocessing_Service should return descriptive error messages that identify the invalid fields and expected types.
**Validates: Requirements 1.3**

### Property 4: Standardized Output Format
*For any* valid input data, the preprocessing output should conform to a standardized schema with consistent column names, data types, and structure.
**Validates: Requirements 1.4**

### Property 5: Preprocessing Logging
*For any* preprocessing operation, the system should create logs containing all preprocessing steps and statistics (e.g., missing value counts, transformations applied).
**Validates: Requirements 1.5**

### Property 6: Hyperparameter Logging
*For any* training run with a set of hyperparameters, all hyperparameters should be logged to MLflow and retrievable from the run metadata.
**Validates: Requirements 2.2**

### Property 7: Training Metrics Logging
*For any* training run, metrics should be logged to MLflow at each epoch and retrievable from the run history.
**Validates: Requirements 2.3**

### Property 8: Model Registration
*For any* completed training run, a model should be registered in the Model_Registry with a unique version number and associated with the originating run.
**Validates: Requirements 2.4**

### Property 9: Evaluation Metrics Logging
*For any* completed training run, evaluation metrics (accuracy, precision, recall, F1) should be logged to MLflow and retrievable from the run metadata.
**Validates: Requirements 2.5**

### Property 10: Complete Metrics Computation
*For any* trained model, the Training_Service should compute all four metrics: accuracy, precision, recall, and F1 score.
**Validates: Requirements 3.1**

### Property 11: Confusion Matrix Artifact
*For any* model evaluation, a confusion matrix artifact should be generated and logged to MLflow, retrievable from the run artifacts.
**Validates: Requirements 3.3**

### Property 12: Metrics Comparison
*For any* two training runs in the same experiment, the system should be able to compare their metrics and return the differences.
**Validates: Requirements 3.4**

### Property 13: Artifact Logging
*For any* artifact generated during training (model files, plots, data files), it should be logged to MLflow and retrievable from the run artifacts.
**Validates: Requirements 4.4**

### Property 14: Artifact Persistence
*For any* data logged to MLflow, it should be persisted to the Artifact_Store (S3) and retrievable using the artifact URI.
**Validates: Requirements 4.5**

### Property 15: Model Artifact Storage
*For any* registered model, the model artifacts should exist in the Artifact_Store and be retrievable using the model version.
**Validates: Requirements 5.2**

### Property 16: Model-Run Association
*For any* registered model, querying the Model_Registry should return the associated MLflow run_id, allowing traceability to training parameters and metrics.
**Validates: Requirements 5.3**

### Property 17: Model Stage Transitions
*For any* registered model, transitioning between stages (Staging → Production → Archived) should update the model stage and be reflected in subsequent queries.
**Validates: Requirements 5.4**

### Property 18: Model Registry Filtering
*For any* query to the Model_Registry with filters (name, version, or stage), all returned models should match the filter criteria.
**Validates: Requirements 5.5**

### Property 19: Input Schema Validation
*For any* input provided to the Prediction_Service, schema validation should occur and reject inputs that don't match the expected feature schema.
**Validates: Requirements 6.2**

### Property 20: Validation Error Response
*For any* invalid input to the Prediction_Service, the response should include a 400 status code and a descriptive error message identifying the validation failure.
**Validates: Requirements 6.3**

### Property 21: Prediction Generation
*For any* valid input to the Prediction_Service, a prediction should be generated and returned in the response.
**Validates: Requirements 6.4**

### Property 22: JSON Response Format
*For any* prediction generated, the response should be valid JSON and parseable by standard JSON parsers.
**Validates: Requirements 6.5**

### Property 23: Preprocessing Consistency (Round-Trip)
*For any* input data, the preprocessing transformations applied during prediction should be identical to those applied during training, ensuring consistent feature engineering.
**Validates: Requirements 6.6**

### Property 24: Health Check Response Structure
*For any* call to the /health endpoint, the response should include status, model_name, model_version, and model_stage fields.
**Validates: Requirements 7.3**

### Property 25: Successful Prediction Status Code
*For any* valid prediction request, the Model_API should return a 200 status code with the prediction result.
**Validates: Requirements 7.5**

### Property 26: Error Status Codes
*For any* error condition (validation failure, model loading error, internal error), the Model_API should return an appropriate HTTP status code (400, 500, 503) with an error message.
**Validates: Requirements 7.6**

### Property 27: Container Port Configuration
*For any* configured port value, the containerized Model_API should expose the API on that port and respond to requests.
**Validates: Requirements 8.4**

### Property 28: Environment Variable Configuration
*For any* values set for MLFLOW_TRACKING_URI and MODEL_NAME environment variables, the container should use those values for MLflow connection and model loading.
**Validates: Requirements 8.5**

### Property 29: Helm Configuration
*For any* configuration values in Helm values.yaml (replicas, resource limits, environment variables), the deployed Kubernetes resources should reflect those values.
**Validates: Requirements 9.4**

### Property 30: Pipeline Failure Handling
*For any* step in the CI/CD pipeline that fails, the pipeline should halt execution and report the failure without proceeding to subsequent steps.
**Validates: Requirements 11.7**

### Property 31: Terraform Outputs
*For any* Terraform apply operation, the Infrastructure_Manager should generate outputs containing resource identifiers (bucket names, role ARNs) for use by other services.
**Validates: Requirements 12.4**

### Property 32: Environment Separation
*For any* environment configuration (dev, staging, production), Terraform should create resources with environment-specific names and tags.
**Validates: Requirements 12.5**

### Property 33: MLflow Port Configuration
*For any* configured port value, the MLflow_Server should expose the tracking UI on that port and respond to HTTP requests.
**Validates: Requirements 13.3**

### Property 34: Experiment Data Persistence
*For any* experiment data logged to MLflow, it should be persisted to the backend store and retrievable after server restart.
**Validates: Requirements 13.4**

### Property 35: Data File Validation
*For any* CSV file added to the data directory, the system should validate the file format and reject files that don't match the expected schema.
**Validates: Requirements 14.2**

### Property 36: Dataset Versioning
*For any* dataset version identifier, the system should be able to load the corresponding dataset and track which models were trained on which version.
**Validates: Requirements 14.4**

### Property 37: Model Artifact Retrieval
*For any* model load operation by the Prediction_Service, the system should retrieve artifacts from the Artifact_Store successfully.
**Validates: Requirements 15.2**

### Property 38: Artifact Versioning
*For any* artifact version stored in the Artifact_Store, the system should be able to retrieve that specific version using the version identifier.
**Validates: Requirements 15.3**

### Property 39: Test Result Reporting
*For any* test execution, the system should generate and report test results including pass/fail status and coverage metrics.
**Validates: Requirements 16.5**

## Error Handling

### 1. Data Preprocessing Errors

**Invalid File Path:**
- Exception: `FileNotFoundError`
- Handling: Log error, return descriptive message to caller
- Recovery: Prompt user to verify file path

**Schema Validation Failure:**
- Exception: `DataValidationError` (custom)
- Handling: Log validation errors, return list of schema mismatches
- Recovery: User corrects data schema

**Missing Value Strategy Error:**
- Exception: `ValueError`
- Handling: Log error, fall back to default strategy (mean)
- Recovery: Continue with fallback strategy

### 2. Model Training Errors

**Data Loading Failure:**
- Exception: `IOError`
- Handling: Log error, halt training
- Recovery: Verify data file exists and is readable

**MLflow Connection Failure:**
- Exception: `ConnectionError`
- Handling: Log error, retry with exponential backoff (3 attempts)
- Recovery: If all retries fail, save model locally and log warning

**Training Convergence Failure:**
- Exception: `ConvergenceWarning`
- Handling: Log warning, complete training with current model
- Recovery: Log metrics indicating non-convergence

**Model Registration Failure:**
- Exception: `MlflowException`
- Handling: Log error, save model locally as backup
- Recovery: Retry registration or manual registration later

### 3. Prediction Service Errors

**Model Loading Failure:**
- Exception: `ModelNotFoundError`
- Handling: Log error, return 503 Service Unavailable
- Recovery: Retry loading, fall back to previous model version

**Input Validation Failure:**
- Exception: `ValidationError` (Pydantic)
- Handling: Return 400 Bad Request with validation details
- Recovery: Client corrects input and retries

**Prediction Failure:**
- Exception: `PredictionError` (custom)
- Handling: Log error with input hash, return 500 Internal Server Error
- Recovery: Log for debugging, alert monitoring system

**Preprocessing Failure:**
- Exception: `PreprocessingError` (custom)
- Handling: Log error, return 400 Bad Request
- Recovery: Client verifies input format

### 4. API Service Errors

**Server Startup Failure:**
- Exception: `RuntimeError`
- Handling: Log error, exit with non-zero code
- Recovery: Container orchestrator restarts service

**Health Check Failure:**
- Exception: Any unhandled exception
- Handling: Return 503 Service Unavailable
- Recovery: Kubernetes marks pod as unhealthy, restarts if needed

**Request Timeout:**
- Exception: `TimeoutError`
- Handling: Return 504 Gateway Timeout
- Recovery: Client retries with backoff

### 5. MLflow Server Errors

**Backend Store Connection Failure:**
- Exception: `ConnectionError`
- Handling: Log error, retry connection
- Recovery: If persistent, alert administrator

**Artifact Store Access Failure:**
- Exception: `S3Error` (boto3)
- Handling: Log error with S3 details, retry with backoff
- Recovery: Verify IAM permissions and S3 bucket access

**Experiment Creation Failure:**
- Exception: `MlflowException`
- Handling: Log error, use default experiment
- Recovery: Continue with default experiment

### 6. Infrastructure Errors

**Terraform Apply Failure:**
- Exception: AWS API errors
- Handling: Log error, rollback changes
- Recovery: Fix configuration, retry apply

**S3 Bucket Creation Failure:**
- Exception: `BucketAlreadyExists`
- Handling: Log warning, use existing bucket if owned
- Recovery: Verify bucket ownership and permissions

**IAM Role Creation Failure:**
- Exception: `AccessDenied`
- Handling: Log error, halt infrastructure provisioning
- Recovery: Verify AWS credentials and permissions

### 7. Kubernetes Deployment Errors

**Pod Startup Failure:**
- Exception: `CrashLoopBackOff`
- Handling: Kubernetes logs error, restarts pod
- Recovery: Check logs, fix configuration, redeploy

**Image Pull Failure:**
- Exception: `ImagePullBackOff`
- Handling: Kubernetes logs error, retries pull
- Recovery: Verify image exists in registry and credentials are correct

**Resource Limit Exceeded:**
- Exception: `OOMKilled`
- Handling: Kubernetes terminates pod, logs event
- Recovery: Increase memory limits in Helm values

**Ingress Configuration Error:**
- Exception: Configuration validation failure
- Handling: Kubernetes rejects configuration
- Recovery: Fix ingress configuration, reapply

### 8. CI/CD Pipeline Errors

**Test Failure:**
- Handling: Pipeline halts, reports failing tests
- Recovery: Developer fixes tests, pushes new commit

**Build Failure:**
- Handling: Pipeline halts, reports build errors
- Recovery: Developer fixes build issues, pushes new commit

**Deployment Failure:**
- Handling: Pipeline halts, preserves previous deployment
- Recovery: Fix deployment configuration, retry pipeline

**Registry Push Failure:**
- Handling: Pipeline halts, logs error
- Recovery: Verify registry credentials, retry pipeline

### Error Logging Strategy

All errors should be logged with:
- Timestamp (ISO 8601 format)
- Error type and message
- Stack trace (for unexpected errors)
- Context (input data hash, model version, etc.)
- Correlation ID (for distributed tracing)

Critical errors should trigger alerts to monitoring systems (e.g., CloudWatch, Prometheus).

## Testing Strategy

### Dual Testing Approach

The MLOps Pipeline requires both unit testing and property-based testing for comprehensive coverage:

**Unit Tests:**
- Verify specific examples and edge cases
- Test integration points between components
- Validate error handling for known failure modes
- Test API endpoints with specific payloads
- Verify configuration loading and validation

**Property-Based Tests:**
- Verify universal properties across all inputs
- Test data preprocessing with randomly generated datasets
- Validate model training with various hyperparameter combinations
- Test prediction service with randomly generated valid/invalid inputs
- Verify MLflow logging with random experiment configurations

Both approaches are complementary and necessary:
- Unit tests catch concrete bugs and verify specific behaviors
- Property tests verify general correctness across input space

### Property-Based Testing Configuration

**Library Selection:** Use `hypothesis` for Python property-based testing

**Test Configuration:**
- Minimum 100 iterations per property test (due to randomization)
- Each property test must reference its design document property
- Tag format: `# Feature: mlops-pipeline, Property {number}: {property_text}`

**Example Property Test Structure:**
```python
from hypothesis import given, strategies as st
import pytest

# Feature: mlops-pipeline, Property 2: Missing Value Handling
@given(
    df=st.dataframes(columns=st.just(['feature_1', 'feature_2', 'target'])),
    strategy=st.sampled_from(['mean', 'median', 'drop'])
)
@pytest.mark.property_test
def test_missing_value_handling(df, strategy):
    """For any dataset with missing values and any strategy,
    output should have no missing values (mean/median) or fewer rows (drop)."""
    result = handle_missing_values(df, strategy)
    if strategy in ['mean', 'median']:
        assert result.isnull().sum().sum() == 0
    elif strategy == 'drop':
        assert len(result) <= len(df)
```

### Unit Testing Strategy

**Test Organization:**
```
tests/
├── unit/
│   ├── test_preprocess.py
│   ├── test_model.py
│   ├── test_train.py
│   ├── test_predict.py
│   └── test_api.py
├── integration/
│   ├── test_api_endpoints.py
│   ├── test_mlflow_integration.py
│   └── test_end_to_end.py
└── property/
    ├── test_preprocess_properties.py
    ├── test_train_properties.py
    └── test_predict_properties.py
```

**Unit Test Coverage:**

1. **Preprocessing Tests:**
   - Test loading valid CSV files
   - Test handling of missing values with each strategy
   - Test error messages for invalid data types
   - Test output schema consistency
   - Test edge cases: empty files, single row, all missing values

2. **Model Tests:**
   - Test model initialization with various hyperparameters
   - Test training with small datasets
   - Test prediction output shapes
   - Test evaluation metric calculations
   - Test model serialization/deserialization

3. **Training Tests:**
   - Test MLflow experiment creation
   - Test hyperparameter logging
   - Test metric logging
   - Test artifact logging
   - Test model registration
   - Test error handling for MLflow connection failures

4. **Prediction Tests:**
   - Test model loading from registry
   - Test input validation with valid/invalid schemas
   - Test prediction generation
   - Test preprocessing consistency
   - Test error responses

5. **API Tests:**
   - Test /health endpoint returns correct structure
   - Test /predict endpoint with valid requests
   - Test /predict endpoint with invalid requests
   - Test error status codes (400, 500, 503)
   - Test API documentation availability

### Integration Testing

**API Integration Tests:**
```python
def test_predict_endpoint_integration():
    """Test complete prediction flow through API."""
    client = TestClient(app)
    response = client.post("/predict", json={
        "features": {"feature_1": 1.5, "feature_2": 2.3}
    })
    assert response.status_code == 200
    assert "prediction" in response.json()
    assert "model_version" in response.json()
```

**MLflow Integration Tests:**
```python
def test_mlflow_tracking_integration():
    """Test complete training flow with MLflow tracking."""
    run_id = train_model(
        data_path="data/test.csv",
        model_type="random_forest",
        hyperparameters={"n_estimators": 10},
        experiment_name="test-experiment"
    )
    
    # Verify run exists in MLflow
    run = mlflow.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert "n_estimators" in run.data.params
    assert "accuracy" in run.data.metrics
```

**End-to-End Tests:**
```python
def test_end_to_end_workflow():
    """Test complete workflow from training to prediction."""
    # Train model
    run_id = train_model(...)
    
    # Register model
    model_version = register_model("test-model", run_id)
    
    # Load model in predictor
    predictor = ModelPredictor("test-model", "Production")
    
    # Generate prediction
    result = predictor.predict({"feature_1": 1.5, "feature_2": 2.3})
    
    assert "prediction" in result
```

### Test Execution

**Local Testing:**
```bash
# Run all tests
pytest tests/

# Run unit tests only
pytest tests/unit/

# Run property tests only
pytest tests/property/ -m property_test

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

**CI/CD Testing:**
- All tests run automatically on push
- Tests must pass before deployment
- Coverage reports uploaded to code coverage service
- Failed tests block merge to main branch

### Test Data Management

**Training Data:**
- Use small synthetic datasets for unit tests
- Use hypothesis to generate random datasets for property tests
- Store test fixtures in `tests/fixtures/`

**Model Artifacts:**
- Mock MLflow responses in unit tests
- Use temporary directories for test artifacts
- Clean up test artifacts after test completion

### Mocking Strategy

**MLflow Mocking:**
```python
@patch('mlflow.start_run')
@patch('mlflow.log_param')
@patch('mlflow.log_metric')
def test_training_with_mocked_mlflow(mock_metric, mock_param, mock_run):
    """Test training logic without actual MLflow server."""
    train_model(...)
    assert mock_param.called
    assert mock_metric.called
```

**S3 Mocking:**
```python
@mock_s3
def test_artifact_storage():
    """Test artifact storage with mocked S3."""
    # Create mock S3 bucket
    s3 = boto3.client('s3')
    s3.create_bucket(Bucket='test-bucket')
    
    # Test artifact upload
    upload_artifact('test-bucket', 'model.pkl', model_data)
    
    # Verify artifact exists
    response = s3.list_objects(Bucket='test-bucket')
    assert 'model.pkl' in [obj['Key'] for obj in response['Contents']]
```

### Performance Testing

While not part of automated testing, performance benchmarks should be established:

**Training Performance:**
- Measure training time for standard dataset sizes
- Monitor memory usage during training
- Track MLflow logging overhead

**Prediction Performance:**
- Measure prediction latency (p50, p95, p99)
- Test throughput with concurrent requests
- Monitor memory usage under load

**API Performance:**
- Load test with tools like `locust` or `k6`
- Target: <100ms prediction latency for p95
- Target: >100 requests/second throughput

### Continuous Testing

**Pre-commit Hooks:**
- Run linting (flake8, black)
- Run type checking (mypy)
- Run fast unit tests

**CI Pipeline:**
- Run all unit tests
- Run property tests
- Run integration tests
- Generate coverage reports
- Run security scans (bandit, safety)

**Monitoring in Production:**
- Track prediction accuracy over time
- Monitor error rates
- Alert on anomalies
- A/B test new model versions
