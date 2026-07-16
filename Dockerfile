FROM python:3.11-slim

WORKDIR /app

# CPU-only torch keeps the image ~5GB smaller than the default CUDA build.
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY model.py generate_data.py app.py ./
COPY checkpoints/ checkpoints/

ENV MPLCONFIGDIR=/tmp/mplconfig

# Hugging Face Spaces routes traffic to 7860; Render/Railway inject $PORT.
EXPOSE 7860
CMD python app.py --host 0.0.0.0 --port ${PORT:-7860}
