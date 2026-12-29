FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --disable-pip-version-check --progress-bar off -r requirements.txt

COPY LICENSE dodari_core.py settings.py tools.py server.py ./

RUN useradd --no-create-home --uid 10001 dodari
USER dodari

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD ["python", "-c", "import urllib.request, settings; urllib.request.urlopen(f'http://127.0.0.1:{settings.SERVER_PORT}{settings.HEALTH_PATH}', timeout=2)"]

CMD ["python", "server.py"]
