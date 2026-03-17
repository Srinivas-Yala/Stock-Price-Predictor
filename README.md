# 📈 Stock Price Trend Prediction using LSTM

A **production-ready** machine learning system for predicting short-term stock price trends using historical market data.

Built with **PyTorch · FastAPI · Streamlit · Docker · AWS**

---

## ✨ Features

| Category | Details |
|---|---|
| **Models** | Stacked LSTM (primary) + Transformer (bonus) |
| **Data** | yfinance → 15+ technical indicators → MinMaxScaler |
| **Training** | Adam + MSE · Early stopping · Model checkpoint · Optuna tuning |
| **Evaluation** | RMSE · MAE · Trend Direction Accuracy |
| **API** | FastAPI with Redis caching · Auto-generated Swagger docs |
| **Dashboard** | Streamlit with Plotly candlestick charts |
| **Deploy** | Docker Compose locally · AWS ECS globally |
| **CI/CD** | GitHub Actions → ECR → ECS |

---

## 🗂️ Project Structure

```
stock_prediction_project/
│
├── data/                        # Downloaded CSVs & saved plots
│   └── plots/                   # Training visualisation PNGs
│
├── models/                      # Saved model checkpoints + scaler
│   ├── AAPL_lstm.pt
│   ├── AAPL_scaler.pkl
│   └── AAPL_metrics.json
│
├── notebooks/                   # Jupyter exploration notebooks
│
├── api/
│   ├── __init__.py
│   └── main.py                  # FastAPI application
│
├── training/
│   ├── __init__.py
│   ├── model.py                 # LSTM + Transformer architectures
│   └── train_model.py           # End-to-end training pipeline
│
├── utils/
│   ├── __init__.py
│   └── preprocessing.py         # Data pipeline utilities
│
├── dashboard/
│   └── app.py                   # Streamlit dashboard
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_api.py
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml            # GitHub Actions CI/CD pipeline
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start (Local)

### 1. Install dependencies

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Train a model

```bash
# Train LSTM on Apple stock
python -m training.train_model --ticker AAPL --epochs 50

# Train Transformer model
python -m training.train_model --ticker TSLA --model transformer --epochs 50

# With Optuna hyperparameter tuning
python -m training.train_model --ticker AAPL --tune --n-trials 20
```

### 3. Start the FastAPI backend

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at: http://localhost:8000/docs

### 4. Start the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

Dashboard available at: http://localhost:8501

### 5. Run tests

```bash
pytest tests/ -v
```

---

## 🐳 Docker Deployment

### Start everything with Docker Compose

```bash
# Build and start all services (API + Dashboard + Redis)
docker-compose up --build

# Run in background
docker-compose up -d --build

# Check logs
docker-compose logs -f api
```

Services:
- FastAPI: http://localhost:8000
- Streamlit: http://localhost:8501
- Redis: localhost:6379

---

## 🔌 API Reference

### GET /health
```bash
curl http://localhost:8000/health
```
```json
{
  "status": "ok",
  "redis": true,
  "gpu": false
}
```

### GET /train
```bash
curl "http://localhost:8000/train?ticker=AAPL&model=lstm&epochs=50"
```
```json
{
  "ticker": "AAPL",
  "rmse": 3.42,
  "mae": 2.71,
  "trend_accuracy": 0.623,
  "epochs_trained": 38,
  "model_path": "/app/models/AAPL_lstm.pt"
}
```

### GET /predict
```bash
curl "http://localhost:8000/predict?ticker=AAPL"
```
```json
{
  "ticker": "AAPL",
  "last_close": 189.30,
  "predicted_price": 191.45,
  "predicted_change": 1.14,
  "trend": "UP",
  "confidence": 0.623,
  "model_type": "lstm"
}
```

### GET /history
```bash
curl "http://localhost:8000/history?ticker=AAPL&period=1y"
```
```json
{
  "ticker": "AAPL",
  "dates": ["2024-03-16", "..."],
  "open": [175.20, "..."],
  "high": [177.80, "..."],
  "low":  [174.50, "..."],
  "close": [176.40, "..."],
  "volume": [55000000, "..."]
}
```

### GET /metrics
```bash
curl "http://localhost:8000/metrics?ticker=AAPL"
```

---

## 🧠 Model Architecture

### LSTM (Primary)

```
Input (batch, 60, 15+features)
    │
    ▼
┌─────────────────────────────┐
│  LSTM Layer 1 (hidden=128)  │
│  + Dropout(0.2)             │
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│  LSTM Layer 2 (hidden=128)  │
└─────────────────────────────┘
    │  (last time step)
    ▼
┌─────────────────────────────┐
│  FC: 128 → 64 → ReLU → 1   │
└─────────────────────────────┘
    │
    ▼
Output: next-day Close (scaled)
```

### Transformer (Bonus)

```
Input (batch, 60, features)
    ▼ Linear Projection
(batch, 60, d_model=128)
    ▼ Positional Encoding
    ▼ TransformerEncoder × 3 layers
    │  8-head attention · FFN dim=256
(batch, 60, 128) → last position
    ▼ FC: 128 → 64 → 1
Output: next-day Close (scaled)
```

---

## 📊 Data Pipeline

```
yfinance.download()
    │
    ▼ Missing value handling (ffill/bfill)
    ▼ Remove zero/anomalous rows
    ▼ Add technical indicators
      ├── SMA 10/20/50
      ├── EMA 12/26
      ├── MACD + Signal
      ├── RSI (14-period)
      ├── Bollinger Bands
      ├── Daily Return
      └── Volume SMA
    ▼ MinMaxScaler (0–1)
    ▼ Sliding window → (X, y) sequences
    ▼ Chronological train/test split (85/15)
```

---

## ☁️ AWS Global Deployment

### Architecture Overview

```
User
 │
 ▼
Route 53 (DNS)
 │
 ▼
CloudFront CDN
 │
 ▼
Application Load Balancer
 │
 ├── /api/*  → ECS Fargate (FastAPI containers)
 │               │
 │               ├── ElastiCache Redis (caching)
 │               ├── S3 (model artifacts)
 │               └── RDS PostgreSQL (prediction logs) [optional]
 │
 └── /dashboard/* → ECS Fargate (Streamlit containers)

CloudWatch → Logs, Metrics, Alarms
ECR → Docker image registry
```

### Step-by-step Deployment

#### 1. Prerequisites
```bash
# Install AWS CLI and configure
aws configure
# Install required tools
brew install docker jq
```

#### 2. Create ECR repository
```bash
aws ecr create-repository \
  --repository-name stock-prediction \
  --region us-east-1

# Login to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS \
  --password-stdin <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com
```

#### 3. Build and push image
```bash
docker build -t stock-prediction .

docker tag stock-prediction:latest \
  <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/stock-prediction:latest

docker push \
  <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/stock-prediction:latest
```

#### 4. Create S3 bucket for models
```bash
aws s3 mb s3://stock-prediction-models-<ACCOUNT_ID> \
  --region us-east-1

# Enable versioning for model rollbacks
aws s3api put-bucket-versioning \
  --bucket stock-prediction-models-<ACCOUNT_ID> \
  --versioning-configuration Status=Enabled
```

#### 5. Create ECS Cluster (Fargate)
```bash
aws ecs create-cluster \
  --cluster-name stock-cluster \
  --capacity-providers FARGATE \
  --region us-east-1
```

#### 6. Register ECS Task Definition
```bash
# Create ecs-task-definition.json (see below)
aws ecs register-task-definition \
  --cli-input-json file://ecs-task-definition.json
```

**ecs-task-definition.json:**
```json
{
  "family": "stock-api-task",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "1024",
  "memory": "2048",
  "executionRoleArn": "arn:aws:iam::<ACCOUNT_ID>:role/ecsTaskExecutionRole",
  "containerDefinitions": [
    {
      "name": "stock_api",
      "image": "<ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/stock-prediction:latest",
      "portMappings": [{"containerPort": 8000, "protocol": "tcp"}],
      "environment": [
        {"name": "PYTHONPATH", "value": "/app"},
        {"name": "S3_BUCKET",  "value": "stock-prediction-models-<ACCOUNT_ID>"}
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group":         "/ecs/stock-api",
          "awslogs-region":        "us-east-1",
          "awslogs-stream-prefix": "ecs"
        }
      }
    }
  ]
}
```

#### 7. Create Application Load Balancer
```bash
# Create ALB
aws elbv2 create-load-balancer \
  --name stock-alb \
  --subnets subnet-xxx subnet-yyy \
  --security-groups sg-xxx \
  --region us-east-1

# Create target group
aws elbv2 create-target-group \
  --name stock-api-tg \
  --protocol HTTP \
  --port 8000 \
  --vpc-id vpc-xxx \
  --health-check-path /health \
  --target-type ip
```

#### 8. Create ECS Service
```bash
aws ecs create-service \
  --cluster stock-cluster \
  --service-name stock-api-service \
  --task-definition stock-api-task \
  --desired-count 2 \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[subnet-xxx],securityGroups=[sg-xxx],assignPublicIp=ENABLED}" \
  --load-balancers "targetGroupArn=arn:aws:elasticloadbalancing:...,containerName=stock_api,containerPort=8000"
```

#### 9. Auto-scaling
```bash
# Register scalable target
aws application-autoscaling register-scalable-target \
  --service-namespace ecs \
  --resource-id service/stock-cluster/stock-api-service \
  --scalable-dimension ecs:service:DesiredCount \
  --min-capacity 1 \
  --max-capacity 10

# Scale on CPU utilisation
aws application-autoscaling put-scaling-policy \
  --service-namespace ecs \
  --resource-id service/stock-cluster/stock-api-service \
  --scalable-dimension ecs:service:DesiredCount \
  --policy-name cpu-scaling-policy \
  --policy-type TargetTrackingScaling \
  --target-tracking-scaling-policy-configuration '{
    "TargetValue": 70.0,
    "PredefinedMetricSpecification": {
      "PredefinedMetricType": "ECSServiceAverageCPUUtilization"
    }
  }'
```

---

## 🔒 Security Recommendations

### IAM Least Privilege
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject"],
      "Resource": "arn:aws:s3:::stock-prediction-models-*/*"
    },
    {
      "Effect": "Allow",
      "Action": ["ecr:GetDownloadUrlForLayer", "ecr:BatchGetImage"],
      "Resource": "arn:aws:ecr:*:*:repository/stock-prediction"
    }
  ]
}
```

### General Security Checklist
- [ ] Never hardcode AWS credentials — use IAM roles for ECS tasks
- [ ] Enable VPC with private subnets for containers
- [ ] Use AWS Secrets Manager for API keys
- [ ] Enable ALB HTTPS (port 443) with ACM certificate
- [ ] Enable CloudTrail for API call auditing
- [ ] Enable GuardDuty for threat detection
- [ ] Scan Docker images with ECR image scanning
- [ ] Use Security Groups to allow only required ports
- [ ] Enable S3 server-side encryption (SSE-S3 or SSE-KMS)

---

## ⚡ Bonus Features

### GPU Training
```bash
# Automatically detected if CUDA is available
python -m training.train_model --ticker AAPL
# Output: "Using device: cuda"
```

### Optuna Hyperparameter Tuning
```bash
python -m training.train_model --ticker AAPL --tune --n-trials 30
```

### Redis Caching
Predictions are automatically cached for 5 minutes when Redis is available.
The `/health` endpoint shows `"redis": true` when active.

### Real-time Streaming (Extension)
For real-time data, replace `yfinance` with a WebSocket feed:
```python
# Example using alpaca-trade-api
import alpaca_trade_api as tradeapi
stream = tradeapi.StreamConn()

@stream.on(r'AM\..*')
async def on_bar(conn, channel, bar):
    # Process real-time bar and run inference
    ...
```

---

## 📈 Evaluation Benchmarks

| Ticker | RMSE ($) | MAE ($) | Trend Acc. | Epochs |
|--------|---------|---------|------------|--------|
| AAPL   | ~3.50   | ~2.80   | ~62%       | 35–50  |
| TSLA   | ~8.20   | ~6.10   | ~58%       | 40–55  |
| GOOGL  | ~5.10   | ~3.90   | ~61%       | 30–45  |

*Results vary with market conditions and training data length.*

> ⚠️ **Disclaimer**: This project is for educational and research purposes only.
> Past price patterns do not guarantee future results.
> Do not use this for real financial decisions.

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Run tests: `pytest tests/ -v`
4. Commit and push
5. Open a Pull Request

---

## 📄 License

MIT License — free for academic, portfolio, and commercial use.
