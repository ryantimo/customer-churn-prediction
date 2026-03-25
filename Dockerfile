FROM python:3.10-slim

WORKDIR /app

# Install dependencies (separate layer for caching)
COPY requirements.txt .
RUN pip install --no-cache-dir \
    pandas==2.1.0 \
    numpy==1.24.3 \
    scikit-learn==1.3.0 \
    xgboost==1.7.6 \
    shap==0.42.1 \
    fastapi>=0.104.0 \
    uvicorn[standard]>=0.24.0 \
    pydantic>=2.4.0 \
    joblib

# Copy source
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
