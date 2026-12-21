FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8000 LENDING_MODEL=/models/lending_model.joblib
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY lending ./lending
USER nobody
EXPOSE 8000
# mount a trained model (python -m lending.train) at /models
CMD ["python", "-m", "lending.api"]
