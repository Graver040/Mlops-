FROM python:3.12-slim

WORKDIR /service
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/service/src

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY models/model.joblib ./models/model.joblib
COPY params.yaml .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]