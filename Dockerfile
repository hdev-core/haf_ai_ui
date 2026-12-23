# Ask Hive, the HAF AI demo front end: one small Python service.
#
# Built like haf_ai's image: python:3.14-slim, dependencies in their own layer, a numeric
# non-root user. The API key is never baked in: it arrives at run time as a Docker secret.

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1

WORKDIR /app
COPY constraints.txt ./
RUN pip install --no-cache-dir -r constraints.txt \
 && groupadd --system --gid 10001 haf_ai_ui \
 && useradd --system --uid 10001 --gid 10001 --home-dir /nonexistent --no-create-home \
      --shell /usr/sbin/nologin haf_ai_ui \
 && mkdir -p /var/lib/haf_ai_ui \
 && chown 10001:10001 /var/lib/haf_ai_ui
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# setuptools pinned (no build isolation, which would fetch the newest one), removed once built.
RUN pip install --no-cache-dir setuptools==84.2.1 \
 && pip install --no-cache-dir --no-deps --no-build-isolation . \
 && pip uninstall --yes setuptools \
 && chmod -R u=rwX,go=rX /app

ARG BUILD_TIME=""
ARG GIT_COMMIT_SHA=""
ARG GIT_CURRENT_BRANCH=""
ARG GIT_HASH="unspecified"

LABEL org.opencontainers.image.created="$BUILD_TIME" \
      org.opencontainers.image.url="https://github.com/hdev-core/haf_ai_ui" \
      org.opencontainers.image.source="https://github.com/hdev-core/haf_ai_ui" \
      org.opencontainers.image.revision="$GIT_COMMIT_SHA" \
      org.opencontainers.image.ref.name="$GIT_CURRENT_BRANCH" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.title="Ask Hive (HAF AI demo)" \
      org.opencontainers.image.description="Demo front end for HAF AI: answers built only from Hive posts, with links"

ENV HAF_AI_UI_GIT_HASH=$GIT_HASH \
    HAF_AI_UI_STATE_DIR=/var/lib/haf_ai_ui

# The day's spending is kept here, so a restart does not reset the daily cap.
VOLUME ["/var/lib/haf_ai_ui"]
USER 10001:10001

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"]
CMD ["haf-ai-ui", "--host", "0.0.0.0", "--port", "8080"]
