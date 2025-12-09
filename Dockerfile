# Production Dockerfile for Poultry Price Predictor

FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements_production.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements_production.txt

# Copy application files
COPY production_training.py .
COPY production_api.py .
COPY automated_scraper.py .
COPY automated_scheduler.py .
COPY data/ ./data/

# Create directories
RUN mkdir -p production_models logs

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run API server (scheduler runs separately)
CMD ["uvicorn", "production_api:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
