# syntax=docker/dockerfile:1
FROM python:3.12-slim

WORKDIR /app

# Cache pip BuildKit : un téléchargement réussi (torch ~220 Mo) est conservé
# d'un build à l'autre, même si une étape suivante échoue.
ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10

# torch CPU dans sa propre couche : indépendante de requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY requirements-extra.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements-extra.txt

COPY . .

ENV PYTHONUNBUFFERED=1
EXPOSE 8000 8501 23000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
