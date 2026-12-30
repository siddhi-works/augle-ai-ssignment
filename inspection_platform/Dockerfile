FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml requirements.lock ./
COPY src src
RUN pip install --no-cache-dir -c requirements.lock .
COPY alembic.ini models.json ./
COPY migrations migrations
ARG COMMIT=unknown
ENV ASSURE_COMMIT=$COMMIT PORT=8000
RUN useradd --system --uid 10001 assure
USER assure
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn assure.api.app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
