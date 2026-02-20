resource "aws_iam_role" "mlflow_role" {
  name = "${var.project_name}-mlflow-role-${var.environment}"
  
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "ec2.amazonaws.com"
        }
      }
    ]
  })
  
  tags = {
    Name        = "MLflow Service Role"
    Environment = var.environment
  }
}

resource "aws_iam_role_policy" "mlflow_s3_policy" {
  name = "${var.project_name}-mlflow-s3-policy"
  role = aws_iam_role.mlflow_role.id
  
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:ListBucket"
        ]
        Resource = [
          aws_s3_bucket.mlflow_artifacts.arn,
          "${aws_s3_bucket.mlflow_artifacts.arn}/*"
        ]
      }
    ]
  })
}

resource "aws_iam_instance_profile" "mlflow_profile" {
  name = "${var.project_name}-mlflow-profile-${var.environment}"
  role = aws_iam_role.mlflow_role.name
}
