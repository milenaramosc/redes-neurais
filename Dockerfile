FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg PYTHONPATH=/app
WORKDIR /app
RUN useradd --create-home --uid 1000 researcher
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir '.[dev]'
USER researcher
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser"]
