#!/bin/sh
# Single-container start (used by Hugging Face Spaces): the API listens only inside the container,
# the Streamlit UI is the public face on $PORT (Spaces expects 7860).
export ENGRAM_API="http://127.0.0.1:8000"
export ENGRAM_DEMO_NOTICE="Public demo: accounts and uploaded documents are wiped whenever this Space restarts. Don't upload anything private."

uvicorn app.api.main:app --host 127.0.0.1 --port 8000 &
streamlit run ui/app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 \
    --server.enableCORS=false --server.enableXsrfProtection=false &

# If either process dies, stop the container so the platform restarts it, instead of serving a half-dead app.
wait -n
exit 1
