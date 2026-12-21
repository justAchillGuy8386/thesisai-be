FROM python:3.11-slim

# Prevent Python from writing .pyc and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies (curl for healthcheck, build tools, ffmpeg for audio processing,
# LibreOffice Impress + fonts for headless PPTX -> PDF slide rendering in Mode B)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    ffmpeg \
    libreoffice-impress \
    fonts-liberation \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose FastAPI port
EXPOSE 8000

# One worker only: the job queue, the AI lock and the login limiter live in this process
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
