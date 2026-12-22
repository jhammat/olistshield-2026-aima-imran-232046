FROM php:8.3-cli-bookworm AS validator
WORKDIR /app
COPY backend/ ./backend/
COPY data/ ./data/
RUN php -l backend/public/index.php \
    && php -l backend/src/LogisticsHelper.php \
    && php -l backend/router.php \
    && php backend/tests/api_test.php

FROM php:8.3-cli-bookworm AS runtime
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl python3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=validator /app/backend ./backend
COPY --from=validator /app/data ./data

ENV DATA_DIR=/app/data
ENV ML_SERVICE_URL=http://ml-service:5000
ENV CORS_ORIGIN=*

EXPOSE 8000
CMD ["php", "-S", "0.0.0.0:8000", "/app/backend/router.php"]
