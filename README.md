# MLOps Pipeline

A production-ready MLOps pipeline system that enables end-to-end machine learning workflows from data preprocessing through model deployment and monitoring.

## Overview

This project provides a complete MLOps solution with:
- **ML Pipeline**: Data preprocessing, model training, evaluation, and prediction
- **MLflow Integration**: Experiment tracking, model registry, and artifact management
- **FastAPI Service**: REST API for model predictions with health checks
- **Kubernetes Deployment**: Helm charts and GitOps configuration for Minikube
- **CI/CD Pipeline**: Automated testing, training, building, and deployment
- **Infrastructure as Code**: Terraform for AWS resource provisioning

## Architecture

```
Developer → Git → CI/CD Pipeline → MLflow Server → Model API → Kubernetes (Minikube)
                                         ↓
                                    S3 Artifacts
```

## Prerequisites

- Python 3.9+
- Docker Desktop
- Minikube
- Helm 3.x
- kubectl
- Terraform (optional, for AWS infrastructure)

## Quick Start

### 1. Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Start MLflow Server (Local)

```bash
# Option 1: Direct command
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 0.0.0.0 --port 5000

# Option 2: Using Docker
docker-compose up mlflow
```

Access MLflow UI at: http://localhost:5000

### 3. Train a Model

```bash
# Basic training
python src/train.py --data data/raw.csv --model-type random_forest

# With custom hyperparameters
python src/train.py \
  --data data/raw.csv \
  --model-type random_forest \
  --n-estimators 200 \
  --max-depth 10 \
  --register-model \
  --model-name ml-model
```

### 4. Run API Locally

```bash
# Set environment variables
export MLFLOW_TRACKING_URI=http://localhost:5000
export MODEL_NAME=ml-model
export MODEL_STAGE=Production

# Run API
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

Access API documentation at: http://localhost:8000/docs

### 5. Test Prediction

```bash
# Health check
curl http://localhost:8000/health

# Make prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"features": {"feature_1": 1.5, "feature_2": 2.3, "feature_3": 0.8}, "return_probabilities": true}'
```

## Project Structure

```
mlops-pipeline/
├── data/                   # Training data
│   └── raw.csv
├── src/                    # ML pipeline components
│   ├── preprocess.py       # Data preprocessing
│   ├── model.py            # Model definitions
│   ├── train.py            # Training orchestration
│   └── predict.py          # Prediction service
├── api/                    # FastAPI application
│   ├── app.py              # API endpoints
│   └── Dockerfile          # API container
├── mlflow/                 # MLflow server
│   ├── mlflow_server.sh    # Startup script
│   └── Dockerfile          # MLflow container
├── helm/                   # Kubernetes Helm charts
│   └── model-api/
├── gitops/                 # GitOps configuration
│   └── model-api/
├── terraform/              # Infrastructure as Code
│   ├── s3.tf
│   ├── iam.tf
│   ├── variables.tf
│   └── outputs.tf
├── notebooks/              # Jupyter notebooks
│   └── exploration.ipynb
├── tests/                  # Test suite
├── .github/workflows/      # CI/CD pipelines
└── requirements.txt        # Python dependencies
```

## Docker Deployment

### Build and Run with Docker Compose

```bash
docker-compose up -d
```

This starts:
- MLflow server on port 5000
- Model API on port 8000

## Kubernetes Deployment (Minikube)

### 1. Start Minikube

```bash
minikube start
minikube addons enable ingress
```

### 2. Deploy with Helm

```bash
helm install model-api helm/model-api/
```

### 3. Access the API

```bash
minikube service model-api
```

## Development

### Run Tests

```bash
pytest tests/ --cov=src --cov-report=html
```

### Explore Data

```bash
jupyter notebook notebooks/exploration.ipynb
```

## Environment Variables

- `MLFLOW_TRACKING_URI`: MLflow server URL (default: http://localhost:5000)
- `MODEL_NAME`: Model name in registry (default: ml-model)
- `MODEL_STAGE`: Model stage to load (default: Production)

## API Documentation

Once the API is running, visit:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Contributing

1. Create a feature branch
2. Make changes and add tests
3. Run tests: `pytest tests/`
4. Submit a pull request

## License

MIT License


## Detailed Setup Instructions

### Prerequisites Installation

#### Python 3.9+
```bash
# Check Python version
python --version

# Install Python 3.9+ if needed
# Windows: Download from python.org
# macOS: brew install python@3.9
# Linux: sudo apt-get install python3.9
```

#### Docker Desktop
1. Download from: https://www.docker.com/products/docker-desktop
2. Install and start Docker Desktop
3. Verify installation:
```bash
docker --version
docker-compose --version
```

#### Minikube (for Kubernetes deployment)
```bash
# Windows (using Chocolatey)
choco install minikube

# macOS
brew install minikube

# Linux
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
sudo install minikube-linux-amd64 /usr/local/bin/minikube

# Verify installation
minikube version
```

#### Helm
```bash
# Windows (using Chocolatey)
choco install kubernetes-helm

# macOS
brew install helm

# Linux
curl https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash

# Verify installation
helm version
```

#### kubectl
```bash
# Windows (using Chocolatey)
choco install kubernetes-cli

# macOS
brew install kubectl

# Linux
sudo apt-get install -y kubectl

# Verify installation
kubectl version --client
```

## Usage Examples

### Training with Different Models

```bash
# Logistic Regression
python src/train.py --data data/raw.csv --model-type logistic_regression

# Random Forest
python src/train.py --data data/raw.csv --model-type random_forest --n-estimators 100 --max-depth 10

# Gradient Boosting
python src/train.py --data data/raw.csv --model-type gradient_boosting --learning-rate 0.1
```

### API Usage Examples

```python
import requests

# Health check
response = requests.get("http://localhost:8000/health")
print(response.json())

# Make prediction
payload = {
    "features": {
        "feature_1": 1.5,
        "feature_2": 2.3,
        "feature_3": 0.8
    },
    "return_probabilities": True
}
response = requests.post("http://localhost:8000/predict", json=payload)
print(response.json())
```

## Troubleshooting

### MLflow Connection Issues
```bash
# Check if MLflow server is running
curl http://localhost:5000/health

# Restart MLflow server
docker-compose restart mlflow
```

### Model Not Found Error
```bash
# List registered models
python -c "import mlflow; client = mlflow.tracking.MlflowClient(); print(client.list_registered_models())"

# Register a model
python src/train.py --data data/raw.csv --register-model --model-name ml-model
```

### Docker Build Issues
```bash
# Clean Docker cache
docker system prune -a

# Rebuild images
docker-compose build --no-cache
```

### Minikube Issues
```bash
# Check Minikube status
minikube status

# Restart Minikube
minikube stop
minikube start

# Enable ingress addon
minikube addons enable ingress
```

## Testing

### Run All Tests
```bash
pytest tests/ -v
```

### Run with Coverage
```bash
pytest tests/ --cov=src --cov-report=html
open htmlcov/index.html  # View coverage report
```

### Run Specific Test File
```bash
pytest tests/test_preprocess.py -v
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `MLFLOW_TRACKING_URI` | MLflow server URL | `http://localhost:5000` |
| `MODEL_NAME` | Model name in registry | `ml-model` |
| `MODEL_STAGE` | Model stage to load | `Production` |
| `API_HOST` | API server host | `0.0.0.0` |
| `API_PORT` | API server port | `8000` |

### Helm Values

Edit `helm/model-api/values.yaml` to customize:
- Replica count
- Resource limits
- Image repository and tag
- MLflow configuration
- Ingress settings

## Monitoring and Logging

### View MLflow Experiments
1. Open http://localhost:5000
2. Navigate to Experiments
3. Compare runs and metrics

### View API Logs
```bash
# Docker logs
docker-compose logs -f model-api

# Kubernetes logs
kubectl logs -f deployment/model-api
```

## Production Deployment

### 1. Build and Push Docker Images
```bash
# Build images
docker build -t your-registry/model-api:v1.0.0 -f api/Dockerfile .
docker build -t your-registry/mlflow:v1.0.0 -f mlflow/Dockerfile mlflow/

# Push to registry
docker push your-registry/model-api:v1.0.0
docker push your-registry/mlflow:v1.0.0
```

### 2. Deploy to Kubernetes
```bash
# Update image in values.yaml
helm upgrade --install model-api helm/model-api/ \
  --set image.repository=your-registry/model-api \
  --set image.tag=v1.0.0

# Or use Kustomize
kubectl apply -k gitops/model-api/overlays/production/
```

### 3. Provision AWS Infrastructure
```bash
cd terraform/
terraform init
terraform plan -var="environment=production"
terraform apply -var="environment=production"
```

## CI/CD Pipeline

The GitHub Actions workflow automatically:
1. Runs tests on every push
2. Trains model on main branch
3. Builds Docker images
4. Deploys to Kubernetes

### Required Secrets
- `MLFLOW_TRACKING_URI`: MLflow server URL
- `REGISTRY_URL`: Container registry URL
- `REGISTRY_USERNAME`: Registry username
- `REGISTRY_PASSWORD`: Registry password
- `KUBECONFIG`: Base64-encoded kubeconfig file

## Architecture Details

### Data Flow
1. Raw data → Preprocessing → Validated data
2. Validated data → Training → Model artifacts
3. Model artifacts → MLflow Registry → S3
4. API loads model → Generates predictions

### Component Communication
- API ↔ MLflow: HTTP REST API
- MLflow ↔ S3: boto3 SDK
- Kubernetes ↔ API: Service mesh
- CI/CD ↔ Kubernetes: kubectl

## Performance Optimization

### Model Caching
The API caches loaded models in memory for faster predictions.

### Horizontal Scaling
Increase replicas in Helm values:
```yaml
replicaCount: 5
```

### Resource Limits
Adjust resource limits based on workload:
```yaml
resources:
  limits:
    cpu: 1000m
    memory: 1Gi
```

## Security Best Practices

1. Use secrets for sensitive data
2. Enable RBAC in Kubernetes
3. Restrict S3 bucket access with IAM policies
4. Use HTTPS for production APIs
5. Regularly update dependencies

## Support and Contribution

For issues and questions:
- Open an issue on GitHub
- Check existing documentation
- Review MLflow and FastAPI docs

## License

MIT License - see LICENSE file for details
