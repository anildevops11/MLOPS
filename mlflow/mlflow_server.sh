#!/bin/bash

# MLflow Server Startup Script
# This script configures and starts the MLflow tracking server

# Configuration from environment variables with defaults
BACKEND_STORE_URI=${BACKEND_STORE_URI:-"sqlite:///mlflow.db"}
ARTIFACT_ROOT=${ARTIFACT_ROOT:-"./mlartifacts"}
HOST=${HOST:-"0.0.0.0"}
PORT=${PORT:-"5000"}

echo "Starting MLflow Server..."
echo "  Backend Store: $BACKEND_STORE_URI"
echo "  Artifact Root: $ARTIFACT_ROOT"
echo "  Host: $HOST"
echo "  Port: $PORT"

# Start MLflow server
mlflow server \
    --backend-store-uri "$BACKEND_STORE_URI" \
    --default-artifact-root "$ARTIFACT_ROOT" \
    --host "$HOST" \
    --port "$PORT"
