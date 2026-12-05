# VoiceGuard — production container.
# Zero third-party runtime/test dependencies: the build performs NO network
# package installs, so it cannot fail on an unpinned or yanked package.
# Base image pinned to an exact patch tag. For bit-for-bit reproducibility in CI, additionally
# pin the digest:  docker pull python:3.12.8-slim-bookworm && docker inspect --format '{{index .RepoDigests 0}}' ...
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    VOICEGUARD_POLICY=/app/config/policy.json

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY config ./config
COPY data ./data
COPY tests ./tests

# Fail the BUILD if the invariant suite fails (fast mode), then drop privileges.
RUN python -m unittest discover -s tests -t tests -q \
 && useradd --create-home --uid 10001 voiceguard \
 && mkdir -p /app/out && chown voiceguard /app/out
USER voiceguard

# One command, end-to-end: generate seeded evaluation data, audit, evaluate, benchmark, report.
CMD ["python", "-m", "voiceguard", "run-all", "--out", "/app/out"]
