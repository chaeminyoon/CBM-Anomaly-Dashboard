# Deployment Guide (Docker & AWS)

This guide covers containerizing and deploying the Ship Shaft CBM Anomaly Detection dashboard using the repository's root `Dockerfile`.

## 1. Local Container Build & Run

From the repository root:

```bash
# Build the container image
docker build -t cbm-anomaly-dashboard .

# Prepare synthetic data & MLflow tracking artifacts (or mount an existing volume)
python evaluation/synthetic_data_generator.py
python training/train_models_mlflow.py

# Run Streamlit on port 8501
docker run --rm -p 8501:8501 \
  -v "$(pwd)/mlflow.db:/app/mlflow.db" \
  -v "$(pwd)/mlruns:/app/mlruns" \
  -v "$(pwd)/preprocessed_shaft_data.parquet:/app/preprocessed_shaft_data.parquet" \
  cbm-anomaly-dashboard
```

Open `http://localhost:8501` in your browser.

## 2. AWS Deployment Options

| Option | Complexity | Best For |
|---|---|---|
| **AWS App Runner** | Low | Quick demos and managed HTTPS autoscaling from ECR |
| **AWS ECS Fargate** | Medium | Production deployment behind an ALB with EFS/S3 model artifacts |
| **AWS EC2** | High | Full host control (e.g., co-locating MLflow server + dashboard) |

### Push to Amazon ECR (App Runner / ECS Fargate)

```bash
export AWS_REGION=ap-northeast-2
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export ECR_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/cbm-dashboard"

aws ecr get-login-password --region "${AWS_REGION}" | \
  docker login --username AWS --password-stdin "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

docker build -t "${ECR_URI}:latest" .
docker push "${ECR_URI}:latest"
```

### Runtime Notes

- **Port**: Streamlit serves on `8501` (`_stcore/health` can be used for ALB/App Runner health checks).
- **Persistence**: In production, point `MLFLOW_TRACKING_URI` in `config.py` (or an environment override) to a managed PostgreSQL/S3-backed MLflow tracking server rather than local `sqlite:///mlflow.db`.
- **Secrets**: Never bake AWS credentials into the image; attach IAM task roles (ECS/App Runner) with read-only S3/ECR permissions.
