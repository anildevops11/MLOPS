# MLOps Pipeline - User Guide

## Table of Contents
1. [What is This Project?](#what-is-this-project)
2. [Who Should Use This?](#who-should-use-this)
3. [Key Features](#key-features)
4. [Use Cases](#use-cases)
5. [How It Works](#how-it-works)
6. [Step-by-Step Tutorials](#step-by-step-tutorials)
7. [Common Scenarios](#common-scenarios)

---

## What is This Project?

This is a **complete MLOps (Machine Learning Operations) pipeline** that helps you:
- Train machine learning models
- Track experiments and compare results
- Deploy models as REST APIs
- Manage the entire ML lifecycle from development to production

Think of it as a **production-ready system** that takes your data, trains a model, and makes it available for predictions through a web API.

---

## Who Should Use This?

### Data Scientists
- Train and experiment with different models
- Track all experiments in one place
- Compare model performance easily

### ML Engineers
- Deploy models to production
- Monitor model performance
- Manage model versions

### DevOps Engineers
- Automate ML workflows
- Deploy on Kubernetes
- Manage infrastructure with code

### Developers
- Integrate ML predictions into applications
- Use simple REST API for predictions
- No ML expertise required to use predictions

---

## Key Features

### 1. **Data Processing**
- Automatically clean and prepare your data
- Handle missing values
- Standardize features

### 2. **Model Training**
- Support for multiple algorithms (Random Forest, Logistic Regression, Gradient Boosting)
- Automatic hyperparameter tracking
- Performance metrics calculation

### 3. **Experiment Tracking (MLflow)**
- Track every training run
- Compare different models
- Store model artifacts safely

### 4. **Model Deployment**
- REST API for predictions
- Health monitoring
- Easy integration with any application

### 5. **Containerization**
- Docker support for consistent environments
- Easy deployment anywhere

### 6. **Kubernetes Deployment**
- Scale to handle many requests
- Automatic recovery from failures
- Load balancing

### 7. **CI/CD Pipeline**
- Automatic testing
- Automatic deployment
- Version control integration

---

## Use Cases

### Use Case 1: Customer Churn Prediction
**Scenario:** A telecom company wants to predict which customers might leave.

**How to use this project:**
1. Prepare customer data (usage patterns, complaints, billing)
2. Train a model using the pipeline
3. Deploy the API
4. Your customer service app calls the API to get churn predictions
5. Take proactive action for at-risk customers

### Use Case 2: Fraud Detection
**Scenario:** A bank needs to detect fraudulent transactions in real-time.

**How to use this project:**
1. Prepare transaction data (amount, location, time, merchant)
2. Train a fraud detection model
3. Deploy the API
4. Your payment system calls the API for each transaction
5. Block suspicious transactions automatically

### Use Case 3: Product Recommendation
**Scenario:** An e-commerce site wants to recommend products to users.

**How to use this project:**
1. Prepare user behavior data (views, purchases, ratings)
2. Train a recommendation model
3. Deploy the API
4. Your website calls the API to get personalized recommendations
5. Show relevant products to increase sales

### Use Case 4: Medical Diagnosis Support
**Scenario:** A hospital wants to assist doctors with preliminary diagnosis.

**How to use this project:**
1. Prepare patient data (symptoms, test results, history)
2. Train a diagnostic model
3. Deploy the API
4. Your medical software calls the API for diagnosis suggestions
5. Doctors review AI suggestions along with their expertise

### Use Case 5: Predictive Maintenance
**Scenario:** A manufacturing company wants to predict equipment failures.

**How to use this project:**
1. Prepare sensor data (temperature, vibration, pressure)
2. Train a failure prediction model
3. Deploy the API
4. Your monitoring system calls the API continuously
5. Schedule maintenance before failures occur

---

## How It Works

### The Big Picture

```
Your Data → Preprocessing → Model Training → MLflow Tracking → Model Registry
                                                                      ↓
Your App ← Predictions ← REST API ← Model Loading ← Production Model
```

### Component Breakdown

#### 1. **Data Preprocessing** (`src/preprocess.py`)
**What it does:**
- Loads your CSV data
- Checks for errors and missing values
- Cleans and transforms data
- Prepares data for training

**Example:**
```python
from preprocess import preprocess_pipeline

# One line to clean your data
clean_data = preprocess_pipeline('data/raw.csv')
```

#### 2. **Model Training** (`src/train.py`)
**What it does:**
- Trains machine learning models
- Logs everything to MLflow
- Saves the trained model
- Calculates performance metrics

**Example:**
```bash
# Train a Random Forest model
python src/train.py --data data/raw.csv --model-type random_forest
```

#### 3. **MLflow Tracking**
**What it does:**
- Records every experiment
- Stores model files
- Tracks metrics (accuracy, precision, etc.)
- Allows comparison of different runs

**How to use:**
- Open http://localhost:5000 in your browser
- See all your experiments
- Compare models side-by-side

#### 4. **Prediction API** (`api/app.py`)
**What it does:**
- Loads the trained model
- Accepts prediction requests
- Returns predictions as JSON
- Provides health status

**Example:**
```bash
# Get a prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"features": {"feature_1": 1.5, "feature_2": 2.3}}'
```

---

## Step-by-Step Tutorials

### Tutorial 1: Train Your First Model (5 minutes)

**Step 1: Prepare Your Environment**
```bash
# Install dependencies
pip install -r requirements.txt
```

**Step 2: Start MLflow Server**
```bash
# In a new terminal
mlflow server --host 0.0.0.0 --port 5000
```

**Step 3: Train a Model**
```bash
# Train with default settings
python src/train.py --data data/raw.csv --model-type random_forest
```

**Step 4: View Results**
- Open http://localhost:5000
- Click on "ml-experiment"
- See your training run with metrics

**What you learned:**
✅ How to train a model
✅ How to track experiments
✅ How to view results

---

### Tutorial 2: Deploy Your Model as an API (10 minutes)

**Step 1: Register Your Model**
```bash
# Train and register
python src/train.py \
  --data data/raw.csv \
  --model-type random_forest \
  --register-model \
  --model-name my-first-model
```

**Step 2: Configure the API**
```bash
# Set environment variables
export MLFLOW_TRACKING_URI=http://localhost:5000
export MODEL_NAME=my-first-model
export MODEL_STAGE=Production
```

**Step 3: Start the API**
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

**Step 4: Test the API**
```bash
# Check health
curl http://localhost:8000/health

# Make a prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "feature_1": 1.5,
      "feature_2": 2.3,
      "feature_3": 0.8
    },
    "return_probabilities": true
  }'
```

**Step 5: View API Documentation**
- Open http://localhost:8000/docs
- See interactive API documentation
- Test endpoints directly in browser

**What you learned:**
✅ How to register a model
✅ How to deploy an API
✅ How to make predictions
✅ How to use API documentation

---

### Tutorial 3: Compare Different Models (15 minutes)

**Step 1: Train Multiple Models**
```bash
# Train Logistic Regression
python src/train.py \
  --data data/raw.csv \
  --model-type logistic_regression \
  --experiment-name model-comparison

# Train Random Forest
python src/train.py \
  --data data/raw.csv \
  --model-type random_forest \
  --n-estimators 100 \
  --experiment-name model-comparison

# Train Gradient Boosting
python src/train.py \
  --data data/raw.csv \
  --model-type gradient_boosting \
  --learning-rate 0.1 \
  --experiment-name model-comparison
```

**Step 2: Compare in MLflow**
- Open http://localhost:5000
- Click on "model-comparison" experiment
- Select all three runs
- Click "Compare"
- View metrics side-by-side

**Step 3: Choose the Best Model**
- Look at accuracy, precision, recall, F1 score
- Consider training time
- Select the best performing model

**Step 4: Promote to Production**
- In MLflow UI, click on the best run
- Click "Register Model"
- Choose "Production" stage

**What you learned:**
✅ How to train multiple models
✅ How to compare performance
✅ How to select the best model
✅ How to promote to production

---

### Tutorial 4: Use Docker for Deployment (20 minutes)

**Step 1: Build Docker Images**
```bash
# Build all services
docker-compose build
```

**Step 2: Start All Services**
```bash
# Start MLflow and API
docker-compose up -d
```

**Step 3: Verify Services**
```bash
# Check running containers
docker-compose ps

# View logs
docker-compose logs -f
```

**Step 4: Train Model in Docker**
```bash
# Access the container
docker-compose exec model-api bash

# Train inside container
python src/train.py --data data/raw.csv --register-model
```

**Step 5: Test the Deployed API**
```bash
# API is now running on port 8000
curl http://localhost:8000/health
```

**Step 6: Stop Services**
```bash
docker-compose down
```

**What you learned:**
✅ How to containerize the application
✅ How to run services with Docker
✅ How to manage containers
✅ How to deploy consistently

---

### Tutorial 5: Deploy to Kubernetes (30 minutes)

**Prerequisites:**
- Minikube installed
- kubectl installed
- Helm installed

**Step 1: Start Minikube**
```bash
minikube start
minikube addons enable ingress
```

**Step 2: Build and Load Image**
```bash
# Build image
docker build -t model-api:latest -f api/Dockerfile .

# Load into Minikube
minikube image load model-api:latest
```

**Step 3: Deploy with Helm**
```bash
# Install the chart
helm install my-model helm/model-api/

# Check deployment
kubectl get pods
kubectl get services
```

**Step 4: Access the API**
```bash
# Get the service URL
minikube service my-model-model-api --url

# Test the API
curl $(minikube service my-model-model-api --url)/health
```

**Step 5: Scale the Deployment**
```bash
# Scale to 3 replicas
kubectl scale deployment/model-api --replicas=3

# Verify
kubectl get pods
```

**Step 6: Update the Deployment**
```bash
# Update with new image
helm upgrade my-model helm/model-api/ \
  --set image.tag=v2.0.0
```

**Step 7: Clean Up**
```bash
# Uninstall
helm uninstall my-model

# Stop Minikube
minikube stop
```

**What you learned:**
✅ How to deploy to Kubernetes
✅ How to use Helm charts
✅ How to scale applications
✅ How to update deployments

---

## Common Scenarios

### Scenario 1: "My Model Accuracy is Low"

**Problem:** Model performance is not good enough.

**Solutions:**

1. **Get More Data**
   - More training examples usually help
   - Ensure data quality

2. **Try Different Models**
   ```bash
   # Try all three model types
   python src/train.py --data data/raw.csv --model-type logistic_regression
   python src/train.py --data data/raw.csv --model-type random_forest
   python src/train.py --data data/raw.csv --model-type gradient_boosting
   ```

3. **Tune Hyperparameters**
   ```bash
   # Experiment with different settings
   python src/train.py \
     --data data/raw.csv \
     --model-type random_forest \
     --n-estimators 200 \
     --max-depth 15
   ```

4. **Check Data Quality**
   - Open `notebooks/exploration.ipynb`
   - Visualize your data
   - Look for patterns and issues

---

### Scenario 2: "API is Slow"

**Problem:** Predictions take too long.

**Solutions:**

1. **Use Simpler Model**
   - Logistic Regression is faster than Random Forest
   - Trade-off between speed and accuracy

2. **Scale Horizontally**
   ```bash
   # Add more API instances
   kubectl scale deployment/model-api --replicas=5
   ```

3. **Optimize Resources**
   ```yaml
   # In helm/model-api/values.yaml
   resources:
     limits:
       cpu: 1000m
       memory: 1Gi
   ```

4. **Use Caching**
   - The API already caches the loaded model
   - Consider caching frequent predictions

---

### Scenario 3: "Need to Update the Model"

**Problem:** Need to deploy a new model version.

**Steps:**

1. **Train New Model**
   ```bash
   python src/train.py \
     --data data/new_data.csv \
     --register-model \
     --model-name ml-model
   ```

2. **Test New Model**
   - Check metrics in MLflow
   - Compare with previous version

3. **Promote to Production**
   - In MLflow UI, transition model to "Production" stage
   - Old model automatically moves to "Archived"

4. **Restart API**
   ```bash
   # Docker
   docker-compose restart model-api
   
   # Kubernetes
   kubectl rollout restart deployment/model-api
   ```

5. **Verify**
   ```bash
   curl http://localhost:8000/health
   # Check model_version in response
   ```

---

### Scenario 4: "Want to Use My Own Data"

**Problem:** Need to use custom dataset.

**Steps:**

1. **Prepare Your CSV File**
   - Must have columns: `feature_1`, `feature_2`, `target`
   - Optional: `feature_3`, `feature_4`, etc.
   - Target should be 0 or 1 for binary classification

   Example format:
   ```csv
   feature_1,feature_2,feature_3,target
   1.5,2.3,0.8,1
   2.1,1.7,1.2,0
   ```

2. **Place File in Data Directory**
   ```bash
   cp your_data.csv data/my_data.csv
   ```

3. **Train with Your Data**
   ```bash
   python src/train.py --data data/my_data.csv --model-type random_forest
   ```

4. **Adjust Preprocessing if Needed**
   - Edit `src/preprocess.py` if you have special requirements
   - Add custom feature engineering

---

### Scenario 5: "Integrate with My Application"

**Problem:** Need to call the API from your app.

**Solutions:**

**Python Application:**
```python
import requests

def get_prediction(features):
    url = "http://localhost:8000/predict"
    payload = {
        "features": features,
        "return_probabilities": True
    }
    response = requests.post(url, json=payload)
    return response.json()

# Use it
result = get_prediction({
    "feature_1": 1.5,
    "feature_2": 2.3,
    "feature_3": 0.8
})
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['probabilities']}")
```

**JavaScript Application:**
```javascript
async function getPrediction(features) {
    const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            features: features,
            return_probabilities: true
        })
    });
    return await response.json();
}

// Use it
const result = await getPrediction({
    feature_1: 1.5,
    feature_2: 2.3,
    feature_3: 0.8
});
console.log('Prediction:', result.prediction);
```

**Java Application:**
```java
import java.net.http.*;
import java.net.URI;

public class MLClient {
    public static String getPrediction(Map<String, Double> features) {
        HttpClient client = HttpClient.newHttpClient();
        
        String json = String.format(
            "{\"features\": %s, \"return_probabilities\": true}",
            new Gson().toJson(features)
        );
        
        HttpRequest request = HttpRequest.newBuilder()
            .uri(URI.create("http://localhost:8000/predict"))
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(json))
            .build();
        
        HttpResponse<String> response = client.send(request, 
            HttpResponse.BodyHandlers.ofString());
        
        return response.body();
    }
}
```

---

## Quick Reference

### Common Commands

```bash
# Training
python src/train.py --data data/raw.csv --model-type random_forest

# Start API
uvicorn api.app:app --host 0.0.0.0 --port 8000

# Docker
docker-compose up -d
docker-compose logs -f
docker-compose down

# Kubernetes
kubectl get pods
kubectl logs deployment/model-api
kubectl scale deployment/model-api --replicas=3

# MLflow
mlflow server --host 0.0.0.0 --port 5000
```

### API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Check API status |
| `/predict` | POST | Get predictions |
| `/docs` | GET | API documentation |
| `/` | GET | API information |

### Model Types

| Type | Speed | Accuracy | Use Case |
|------|-------|----------|----------|
| `logistic_regression` | Fast | Good | Simple problems, baseline |
| `random_forest` | Medium | Better | Most use cases |
| `gradient_boosting` | Slow | Best | When accuracy is critical |

---

## Getting Help

### Check Logs
```bash
# API logs
docker-compose logs model-api

# MLflow logs
docker-compose logs mlflow

# Kubernetes logs
kubectl logs deployment/model-api
```

### Common Error Messages

**"Model not found"**
- Solution: Register a model first with `--register-model` flag

**"Connection refused to MLflow"**
- Solution: Make sure MLflow server is running on port 5000

**"Invalid input schema"**
- Solution: Check that your features match the expected format

**"Out of memory"**
- Solution: Reduce model complexity or increase container memory

---

## Best Practices

### 1. Always Track Experiments
- Use meaningful experiment names
- Add tags to runs for easy filtering
- Document what you changed

### 2. Version Your Data
- Keep track of which data version trained which model
- Use data versioning tools like DVC

### 3. Monitor in Production
- Check `/health` endpoint regularly
- Set up alerts for failures
- Monitor prediction latency

### 4. Test Before Deploying
- Always test new models on validation data
- Compare with current production model
- Do A/B testing when possible

### 5. Keep Models Updated
- Retrain regularly with new data
- Monitor for model drift
- Have a rollback plan

---

## Next Steps

1. **Start Simple**: Follow Tutorial 1 to train your first model
2. **Experiment**: Try different models and compare results
3. **Deploy**: Use Docker to deploy your API
4. **Scale**: Move to Kubernetes for production
5. **Automate**: Set up CI/CD pipeline for continuous deployment

## Resources

- MLflow Documentation: https://mlflow.org/docs/latest/index.html
- FastAPI Documentation: https://fastapi.tiangolo.com/
- Kubernetes Documentation: https://kubernetes.io/docs/home/
- Scikit-learn Documentation: https://scikit-learn.org/

---

**Happy ML Engineering! 🚀**
