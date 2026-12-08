# One image for the whole app. Default command (start.sh) runs API + UI together, which is what
# Hugging Face Spaces needs; docker-compose overrides the command to run them as separate services.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
WORKDIR /srv

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Download the models while building, so the first start does not wait for them
# (and a Space does not need internet access to Hugging Face at run time).
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"

COPY app ./app
COPY ui ./ui
COPY .streamlit ./.streamlit
COPY start.sh ./start.sh

# Spaces runs containers as user id 1000. The data folder must be writable by that user.
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh \
    && useradd -m -u 1000 engram && mkdir -p /srv/data && chown -R engram /srv /models
USER engram

EXPOSE 7860 8000 8501
CMD ["./start.sh"]
