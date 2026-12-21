FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.8.2 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH=/app/.venv/bin:$PATH
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra events --no-install-project
COPY src src
COPY sim sim
COPY workloads workloads
COPY benchmarks benchmarks
RUN uv sync --frozen --no-dev --extra events
RUN useradd --system --uid 10001 app
USER app
EXPOSE 8080
CMD ["python", "-m", "scheduler", "/config/gateway.yaml", "--host", "0.0.0.0"]
