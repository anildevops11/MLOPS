FROM python:3.9-slim

# Set working directory
WORKDIR /mlflow

# Install MLflow and dependencies
RUN pip install --no-cache-dir \
    mlflow==2.8.0 \
    boto3==1.28.0 \
    psycopg2-binary==2.9.9

# Copy startup script
COPY mlflow_server.sh /mlflow/mlflow_server.sh
RUN chmod +x /mlflow/mlflow_server.sh

# Expose MLflow port
EXPOSE 5000

# Set default environment variables
ENV BACKEND_STORE_URI="sqlite:///mlflow.db"
ENV ARTIFACT_ROOT="./mlartifacts"
ENV HOST="0.0.0.0"
ENV PORT="5000"

# Run MLflow server
CMD ["/mlflow/mlflow_server.sh"]
