FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY api/ ./api/

# Set environment variables
ENV MLFLOW_TRACKING_URI="http://mlflow:5000"
ENV MODEL_NAME="ml-model"
ENV MODEL_STAGE="Production"
ENV API_HOST="0.0.0.0"
ENV API_PORT="8000"

# Expose API port
EXPOSE 8000

# Run FastAPI application
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
