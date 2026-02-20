output "s3_bucket_name" {
  description = "Name of the S3 bucket for MLflow artifacts"
  value       = aws_s3_bucket.mlflow_artifacts.id
}

output "s3_bucket_arn" {
  description = "ARN of the S3 bucket for MLflow artifacts"
  value       = aws_s3_bucket.mlflow_artifacts.arn
}

output "mlflow_role_arn" {
  description = "ARN of the IAM role for MLflow service"
  value       = aws_iam_role.mlflow_role.arn
}

output "mlflow_instance_profile_name" {
  description = "Name of the IAM instance profile for MLflow"
  value       = aws_iam_instance_profile.mlflow_profile.name
}

output "region" {
  description = "AWS region"
  value       = var.region
}

output "environment" {
  description = "Environment name"
  value       = var.environment
}
