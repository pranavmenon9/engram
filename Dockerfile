# One image for both the API and the Streamlit UI (docker-compose picks the command).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
WORKDIR /srv

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY app ./app
COPY ui ./ui
COPY .streamlit ./.streamlit

# Run as a normal user, not root.
RUN useradd -m engram && mkdir -p /srv/data /models && chown -R engram /srv /models
USER engram

EXPOSE 8000 8501
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
