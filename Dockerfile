FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /research
ENV OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
COPY . .
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -e '.[test]'
CMD ["python", "-m", "pytest", "-q"]
