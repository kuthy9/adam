FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY pyproject.toml ./
COPY adam ./adam
RUN pip install --no-cache-dir .

# 状态、日志、基因和配置都通过卷挂进来，见 docker-compose.yml
CMD ["adam", "--config", "config.yaml", "run", "--auto-birth", "genomes/gen1.yaml"]
