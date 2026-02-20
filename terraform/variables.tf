variable "environment" {
  description = "Environment name (dev, staging, production)"
  type        = string
  default     = "dev"
}

variable "region" {
  description = "AWS region"
  type        = string
  default     = "us-east-1"
}

variable "bucket_name_prefix" {
  description = "Prefix for S3 bucket names"
  type        = string
  default     = "mlops-artifacts"
}

variable "project_name" {
  description = "Project name for resource naming"
  type        = string
  default     = "mlops-pipeline"
}
