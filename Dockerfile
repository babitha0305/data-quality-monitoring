# Runs the pipeline in a clean, reproducible container:
#   docker build -t dq-pipeline .
#   docker run --rm -v "${PWD}/output:/app/output" dq-pipeline
FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml .
COPY dq/ dq/
COPY sql/ sql/

# real data (fresh download from GitHub), then validation mode
CMD ["sh", "-c", "python -m dq ci-run --fetch && python -m dq generate && python -m dq run --full-refresh"]
