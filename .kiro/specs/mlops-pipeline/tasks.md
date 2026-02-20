# Implementation Plan: MLOps Pipeline

## Overview

This implementation plan breaks down the MLOps Pipeline into discrete, incremental coding tasks. The implementation uses Python for ML components (preprocessing, training, prediction, API) and follows a bottom-up approach: core utilities → ML pipeline → API service → containerization → Kubernetes deployment → CI/CD → infrastructure.

Each task builds on previous work and includes testing sub-tasks to validate functionality early. The plan assumes Docker Desktop and Minikube are installed and configured.

## Tasks

- [x] 1. Set up project structure and dependencies
  - Create directory structure: data/, src/, api/, mlflow/, helm/, gitops/, terraform/, notebooks/, tests/
  - Create requirements.txt with core dependencies: pandas, numpy, scikit-learn, mlflow, fastapi, uvicorn, pydantic, boto3, pytest, hypothesis
  - Create .gitignore for Python, data files, and MLflow artifacts
  - Create README.md with project overview and setup instructions
  - _Requirements: 17.1, 17.2_

- [ ] 2. Implement data preprocessing component
  - [x] 2.1 Create preprocess.py with data loading and validation functions
    - Implement `load_data(file_path: str) -> pd.DataFrame`
    - Implement `validate_data(df: pd.DataFrame) -> Tuple[bool, List[str]]`
    - Implement `handle_missing_values(df: pd.DataFrame, strategy: str) -> pd.DataFrame`
    - Implement `transform_features(df: pd.DataFrame) -> pd.DataFrame`
    - Implement `preprocess_pipeline(file_path: str) -> pd.DataFrame`
    - Add error handling for FileNotFoundError, DataValidationError, ValueError
    - Add logging for preprocessing steps and statistics
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_
  
  - [ ]* 2.2 Write property test for data loading validation
    - **Property 1: Data Loading Validation**
    - **Validates: Requirements 1.1**
  
  - [ ]* 2.3 Write property test for missing value handling
    - **Property 2: Missing Value Handling**
    - **Validates: Requirements 1.2**
  
  - [ ]* 2.4 Write property test for invalid data type errors
    - **Property 3: Invalid Data Type Error Messages**
    - **Validates: Requirements 1.3**
  
  - [ ]* 2.5 Write property test for standardized output format
    - **Property 4: Standardized Output Format**
    - **Validates: Requirements 1.4**
  
  - [ ]* 2.6 Write unit tests for preprocessing edge cases
    - Test empty files, single row, all missing values
    - Test various missing value strategies
    - _Requirements: 1.1, 1.2, 1.3, 1.4_

- [ ] 3. Implement model component
  - [x] 3.1 Create model.py with model class and factory
    - Implement `MLModel` base class with train(), predict(), evaluate() methods
    - Implement `create_model(model_type: str, hyperparameters: Dict) -> MLModel`
    - Support model types: logistic_regression, random_forest, gradient_boosting
    - Add hyperparameter validation
    - _Requirements: 2.6_
  
  - [ ]* 3.2 Write unit tests for model creation and training
    - Test model initialization with various hyperparameters
    - Test training with small synthetic datasets
    - Test prediction output shapes
    - _Requirements: 2.6_

- [ ] 4. Implement training component with MLflow integration
  - [x] 4.1 Create train.py with MLflow tracking
    - Implement `setup_mlflow(tracking_uri: str, experiment_name: str) -> None`
    - Implement `train_model(data_path, model_type, hyperparameters, experiment_name) -> str`
    - Implement `log_metrics(metrics: Dict[str, float]) -> None`
    - Implement `log_artifacts(artifact_paths: List[str]) -> None`
    - Implement `register_model(model_name: str, run_id: str) -> str`
    - Add MLflow connection error handling with retry logic
    - Add logging for training progress
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 4.1, 4.2, 4.3, 4.4_
  
  - [ ]* 4.2 Write property test for hyperparameter logging
    - **Property 6: Hyperparameter Logging**
    - **Validates: Requirements 2.2**
  
  - [ ]* 4.3 Write property test for training metrics logging
    - **Property 7: Training Metrics Logging**
    - **Validates: Requirements 2.3**
  
  - [ ]* 4.4 Write property test for model registration
    - **Property 8: Model Registration**
    - **Validates: Requirements 2.4**
  
  - [ ]* 4.5 Write property test for artifact logging
    - **Property 13: Artifact Logging**
    - **Validates: Requirements 4.4**
  
  - [ ]* 4.6 Write unit tests for MLflow integration
    - Test experiment creation
    - Test metric and parameter logging with mocked MLflow
    - Test error handling for connection failures
    - _Requirements: 2.2, 2.3, 2.4, 4.1, 4.4_

- [ ] 5. Implement model evaluation
  - [ ] 5.1 Add evaluation functions to train.py
    - Implement computation of accuracy, precision, recall, F1 score
    - Implement confusion matrix generation and plotting
    - Implement metrics comparison between runs
    - Log evaluation metrics and confusion matrix to MLflow
    - _Requirements: 3.1, 3.2, 3.3, 3.4_
  
  - [ ]* 5.2 Write property test for complete metrics computation
    - **Property 10: Complete Metrics Computation**
    - **Validates: Requirements 3.1**
  
  - [ ]* 5.3 Write property test for confusion matrix artifact
    - **Property 11: Confusion Matrix Artifact**
    - **Validates: Requirements 3.3**
  
  - [ ]* 5.4 Write unit tests for evaluation metrics
    - Test metric calculations with known inputs
    - Test confusion matrix generation
    - _Requirements: 3.1, 3.3_

- [ ] 6. Checkpoint - Ensure ML pipeline tests pass
  - Run all preprocessing, model, and training tests
  - Verify MLflow logging works with local MLflow server
  - Ask the user if questions arise

- [ ] 7. Implement prediction component
  - [x] 7.1 Create predict.py with ModelPredictor class
    - Implement `ModelPredictor.__init__(model_name: str, model_stage: str)`
    - Implement `load_model() -> None` with model caching
    - Implement `preprocess_input(raw_input: Dict) -> np.ndarray`
    - Implement `predict(input_data: Dict) -> Dict`
    - Implement `predict_batch(input_batch: List[Dict]) -> List[Dict]`
    - Add error handling for ModelNotFoundError, ValidationError, PredictionError
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6_
  
  - [ ]* 7.2 Write property test for input schema validation
    - **Property 19: Input Schema Validation**
    - **Validates: Requirements 6.2**
  
  - [ ]* 7.3 Write property test for validation error responses
    - **Property 20: Validation Error Response**
    - **Validates: Requirements 6.3**
  
  - [ ]* 7.4 Write property test for prediction generation
    - **Property 21: Prediction Generation**
    - **Validates: Requirements 6.4**
  
  - [ ]* 7.5 Write property test for preprocessing consistency
    - **Property 23: Preprocessing Consistency (Round-Trip)**
    - **Validates: Requirements 6.6**
  
  - [ ]* 7.6 Write unit tests for prediction service
    - Test model loading from registry
    - Test prediction with valid/invalid inputs
    - Test error handling
    - _Requirements: 6.1, 6.2, 6.3, 6.4_

- [ ] 8. Implement FastAPI application
  - [x] 8.1 Create api/app.py with FastAPI endpoints
    - Implement Pydantic models: PredictionRequest, PredictionResponse, HealthResponse
    - Implement GET /health endpoint
    - Implement POST /predict endpoint
    - Add request validation with Pydantic
    - Add error handlers for 400, 500, 503 responses
    - Configure CORS if needed
    - Add startup event to load model
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7_
  
  - [ ]* 8.2 Write property test for health check response structure
    - **Property 24: Health Check Response Structure**
    - **Validates: Requirements 7.3**
  
  - [ ]* 8.3 Write property test for successful prediction status code
    - **Property 25: Successful Prediction Status Code**
    - **Validates: Requirements 7.5**
  
  - [ ]* 8.4 Write property test for error status codes
    - **Property 26: Error Status Codes**
    - **Validates: Requirements 7.6**
  
  - [ ]* 8.5 Write integration tests for API endpoints
    - Test /health endpoint with TestClient
    - Test /predict endpoint with valid/invalid requests
    - Test error responses
    - _Requirements: 7.1, 7.2, 7.3, 7.5, 7.6_

- [ ] 9. Checkpoint - Ensure API tests pass
  - Run all API unit and integration tests
  - Manually test API with uvicorn locally
  - Ask the user if questions arise

- [ ] 10. Create sample training data
  - [x] 10.1 Generate synthetic training dataset
    - Create data/raw.csv with sample features and target
    - Add data validation script
    - Document data schema in README
    - _Requirements: 14.1, 14.2_
  
  - [ ]* 10.2 Write property test for data file validation
    - **Property 35: Data File Validation**
    - **Validates: Requirements 14.2**

- [ ] 11. Create Jupyter exploration notebook
  - [x] 11.1 Create notebooks/exploration.ipynb
    - Add cells for data loading and visualization
    - Add cells for basic model training
    - Add cells for evaluation and metrics
    - Add markdown documentation
    - _Requirements: 18.1, 18.2, 18.3, 18.4_

- [ ] 12. Implement MLflow server configuration
  - [x] 12.1 Create mlflow/mlflow_server.sh startup script
    - Configure backend store URI (SQLite for local)
    - Configure artifact root (S3 or local)
    - Set host and port
    - Add environment variable support
    - _Requirements: 13.2, 13.3, 13.4, 13.5_
  
  - [x] 12.2 Create mlflow/Dockerfile for MLflow server
    - Base image: python:3.9-slim
    - Install mlflow, boto3, psycopg2-binary
    - Copy startup script
    - Expose port 5000
    - Set CMD to run startup script
    - _Requirements: 13.1_
  
  - [ ]* 12.3 Write property test for MLflow port configuration
    - **Property 33: MLflow Port Configuration**
    - **Validates: Requirements 13.3**

- [ ] 13. Implement API containerization
  - [x] 13.1 Create api/Dockerfile for Model API
    - Base image: python:3.9-slim
    - Copy requirements.txt and install dependencies
    - Copy src/ and api/ directories
    - Set environment variables: MLFLOW_TRACKING_URI, MODEL_NAME, MODEL_STAGE
    - Expose port 8000
    - Set CMD to run uvicorn
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5_
  
  - [ ]* 13.2 Write property test for container port configuration
    - **Property 27: Container Port Configuration**
    - **Validates: Requirements 8.4**
  
  - [ ]* 13.3 Write property test for environment variable configuration
    - **Property 28: Environment Variable Configuration**
    - **Validates: Requirements 8.5**
  
  - [x] 13.4 Create docker-compose.yml for local testing
    - Define mlflow service
    - Define model-api service
    - Configure networking between services
    - Add volume mounts for data and artifacts
    - _Requirements: 8.1, 13.1_

- [ ] 14. Test Docker containers locally
  - Build MLflow Docker image with Docker Desktop
  - Build Model API Docker image with Docker Desktop
  - Run docker-compose up and verify services start
  - Test API endpoints through Docker
  - Verify MLflow UI is accessible
  - _Requirements: 8.1, 8.2, 13.1, 13.2_

- [ ] 15. Checkpoint - Ensure containers work locally
  - Verify both containers build successfully
  - Verify services communicate correctly
  - Ask the user if questions arise

- [ ] 16. Create Helm charts for Kubernetes deployment
  - [x] 16.1 Create helm/model-api/Chart.yaml
    - Define chart metadata: name, version, description
    - _Requirements: 9.1_
  
  - [x] 16.2 Create helm/model-api/values.yaml
    - Define default values: replicaCount, image, resources, mlflow config
    - Add environment-specific value overrides
    - _Requirements: 9.4_
  
  - [x] 16.3 Create helm/model-api/templates/deployment.yaml
    - Define Deployment resource with configurable replicas
    - Add container spec with image, ports, env vars
    - Add resource limits and requests
    - Add liveness and readiness probes
    - _Requirements: 9.2, 9.3, 9.4_
  
  - [x] 16.4 Create helm/model-api/templates/service.yaml
    - Define Service resource (ClusterIP)
    - Configure port mapping
    - Add selector labels
    - _Requirements: 9.2, 9.5_
  
  - [x] 16.5 Create helm/model-api/templates/ingress.yaml
    - Define Ingress resource
    - Configure host and path routing
    - Add annotations for ingress controller
    - _Requirements: 9.2, 9.6_
  
  - [ ]* 16.6 Write property test for Helm configuration
    - **Property 29: Helm Configuration**
    - **Validates: Requirements 9.4**

- [ ] 17. Create GitOps configuration with Kustomize
  - [x] 17.1 Create gitops/model-api/base/kustomization.yaml
    - Define base resources: deployment, service, ingress
    - Add common labels
    - _Requirements: 10.1_
  
  - [x] 17.2 Create gitops/model-api/base/deployment.yaml
    - Define base Deployment manifest
    - _Requirements: 10.1_
  
  - [x] 17.3 Create gitops/model-api/base/service.yaml
    - Define base Service manifest
    - _Requirements: 10.1_
  
  - [x] 17.4 Create gitops/model-api/base/ingress.yaml
    - Define base Ingress manifest
    - _Requirements: 10.1_
  
  - [x] 17.5 Create gitops/model-api/overlays/production/kustomization.yaml
    - Define production overlay with replica count
    - Override image tag
    - Add production-specific labels
    - _Requirements: 10.2, 10.3_

- [ ] 18. Test Kubernetes deployment on Minikube
  - Start Minikube cluster
  - Enable ingress addon: `minikube addons enable ingress`
  - Install Helm chart: `helm install model-api helm/model-api/`
  - Verify pods are running: `kubectl get pods`
  - Verify service is created: `kubectl get svc`
  - Test API through Minikube: `minikube service model-api`
  - _Requirements: 9.3, 9.5, 9.6_

- [ ] 19. Checkpoint - Ensure Kubernetes deployment works
  - Verify all Kubernetes resources are created
  - Verify API is accessible through ingress
  - Ask the user if questions arise

- [ ] 20. Implement Terraform infrastructure
  - [x] 20.1 Create terraform/main.tf with provider configuration
    - Configure AWS provider
    - Define backend for state storage
    - _Requirements: 12.1, 12.2_
  
  - [x] 20.2 Create terraform/s3.tf for artifact storage
    - Define S3 bucket resource for MLflow artifacts
    - Enable versioning
    - Add lifecycle rules
    - Add tags
    - _Requirements: 12.1, 15.3_
  
  - [x] 20.3 Create terraform/iam.tf for service roles
    - Define IAM role for MLflow service
    - Define IAM policy for S3 access
    - Attach policy to role
    - _Requirements: 12.2_
  
  - [x] 20.4 Create terraform/outputs.tf
    - Output S3 bucket name
    - Output IAM role ARN
    - _Requirements: 12.4_
  
  - [x] 20.5 Create terraform/variables.tf
    - Define environment variable
    - Define region variable
    - Define bucket name prefix
    - _Requirements: 12.5_
  
  - [ ]* 20.6 Write property test for Terraform outputs
    - **Property 31: Terraform Outputs**
    - **Validates: Requirements 12.4**
  
  - [ ]* 20.7 Write property test for environment separation
    - **Property 32: Environment Separation**
    - **Validates: Requirements 12.5**

- [ ] 21. Create CI/CD pipeline with GitHub Actions
  - [x] 21.1 Create .github/workflows/mlops-pipeline.yml
    - Define workflow triggers: push to main, pull requests
    - _Requirements: 11.1_
  
  - [x] 21.2 Add test job to workflow
    - Set up Python environment
    - Install dependencies
    - Run pytest with coverage
    - Upload coverage reports
    - _Requirements: 11.2, 16.5, 16.6_
  
  - [x] 21.3 Add train job to workflow
    - Depend on test job
    - Set up MLflow connection
    - Run training script
    - Log results to MLflow
    - _Requirements: 11.3_
  
  - [x] 21.4 Add build job to workflow
    - Depend on train job
    - Build Docker image with Docker Desktop
    - Tag image with commit SHA
    - Push to container registry
    - _Requirements: 11.4, 11.5_
  
  - [x] 21.5 Add deploy job to workflow
    - Depend on build job
    - Update Kubernetes deployment with new image
    - Verify deployment success
    - _Requirements: 11.6_
  
  - [ ]* 21.6 Write property test for pipeline failure handling
    - **Property 30: Pipeline Failure Handling**
    - **Validates: Requirements 11.7**

- [ ] 22. Add comprehensive property-based tests
  - [ ]* 22.1 Write property test for preprocessing logging
    - **Property 5: Preprocessing Logging**
    - **Validates: Requirements 1.5**
  
  - [ ]* 22.2 Write property test for evaluation metrics logging
    - **Property 9: Evaluation Metrics Logging**
    - **Validates: Requirements 2.5**
  
  - [ ]* 22.3 Write property test for metrics comparison
    - **Property 12: Metrics Comparison**
    - **Validates: Requirements 3.4**
  
  - [ ]* 22.4 Write property test for artifact persistence
    - **Property 14: Artifact Persistence**
    - **Validates: Requirements 4.5**
  
  - [ ]* 22.5 Write property test for model artifact storage
    - **Property 15: Model Artifact Storage**
    - **Validates: Requirements 5.2**
  
  - [ ]* 22.6 Write property test for model-run association
    - **Property 16: Model-Run Association**
    - **Validates: Requirements 5.3**
  
  - [ ]* 22.7 Write property test for model stage transitions
    - **Property 17: Model Stage Transitions**
    - **Validates: Requirements 5.4**
  
  - [ ]* 22.8 Write property test for model registry filtering
    - **Property 18: Model Registry Filtering**
    - **Validates: Requirements 5.5**
  
  - [ ]* 22.9 Write property test for JSON response format
    - **Property 22: JSON Response Format**
    - **Validates: Requirements 6.5**
  
  - [ ]* 22.10 Write property test for model artifact retrieval
    - **Property 37: Model Artifact Retrieval**
    - **Validates: Requirements 15.2**
  
  - [ ]* 22.11 Write property test for artifact versioning
    - **Property 38: Artifact Versioning**
    - **Validates: Requirements 15.3**
  
  - [ ]* 22.12 Write property test for experiment data persistence
    - **Property 34: Experiment Data Persistence**
    - **Validates: Requirements 13.4**
  
  - [ ]* 22.13 Write property test for dataset versioning
    - **Property 36: Dataset Versioning**
    - **Validates: Requirements 14.4**
  
  - [ ]* 22.14 Write property test for test result reporting
    - **Property 39: Test Result Reporting**
    - **Validates: Requirements 16.5**

- [ ] 23. Update documentation
  - [x] 23.1 Update README.md with complete setup instructions
    - Add prerequisites: Python 3.9+, Docker Desktop, Minikube, Helm, kubectl
    - Add installation steps
    - Add usage examples for training and prediction
    - Add Minikube setup instructions
    - Add Docker Desktop setup instructions
    - Add troubleshooting section
    - _Requirements: 17.1, 8.6, 9.7_
  
  - [ ] 23.2 Add inline code documentation
    - Add docstrings to all functions and classes
    - Add type hints throughout codebase
    - Add comments for complex logic
    - _Requirements: 17.4_
  
  - [ ] 23.3 Document environment variables and configuration
    - Create CONFIGURATION.md with all env vars
    - Document Helm values
    - Document Terraform variables
    - _Requirements: 17.5_

- [ ] 24. Final checkpoint - Run complete end-to-end test
  - Train a model locally and verify MLflow tracking
  - Build and run containers with Docker Desktop
  - Deploy to Minikube with Helm
  - Test prediction API through Minikube ingress
  - Verify all tests pass
  - Ensure all documentation is complete
  - Ask the user if questions arise

## Notes

- Tasks marked with `*` are optional property-based and unit tests that can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation at key milestones
- Property tests validate universal correctness properties using hypothesis library (minimum 100 iterations each)
- Unit tests validate specific examples and edge cases
- The implementation uses Python for all ML components and API
- Docker Desktop is used for all containerization
- Minikube is used for local Kubernetes testing
- All property tests should be tagged with: `# Feature: mlops-pipeline, Property {number}: {property_text}`
