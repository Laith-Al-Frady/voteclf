# Same Python, Java and library versions as the published numbers.
# linux/amd64 is fixed on purpose: ARM rounds differently and has other wheels.
FROM --platform=linux/amd64 eclipse-temurin:25-jre AS java

FROM --platform=linux/amd64 python:3.13-slim-bookworm
COPY --from=java /opt/java/openjdk /opt/java/openjdk

ENV JAVA_HOME=/opt/java/openjdk \
    PATH=/opt/java/openjdk/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    OPENBLAS_CORETYPE=Haswell \
    NUMBA_CPU_NAME=haswell

# libgomp1: scikit-learn's OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.lock ./
# The h2o package brings its own h2o.jar, so lib/h2o.jar is not needed here.
RUN pip install --no-cache-dir -r requirements.lock

COPY pyproject.toml README.md LICENSE ./
COPY voteclf ./voteclf
COPY examples ./examples
COPY scripts ./scripts
RUN pip install --no-cache-dir --no-deps -e . && java -version

CMD ["python", "scripts/reproduce.py"]
