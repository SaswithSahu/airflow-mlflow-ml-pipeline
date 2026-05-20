FROM python:3.10-slim

# =========================
# SYSTEM SETTINGS
# =========================
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# =========================
# WORKDIR
# =========================
WORKDIR /app

# =========================
# INSTALL SYSTEM DEPENDENCIES
# =========================
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# =========================
# INSTALL PYTHON DEPENDENCIES
# =========================
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# =========================
# COPY PROJECT
# =========================
COPY . .

# =========================
# PYTHON PATH
# =========================
ENV PYTHONPATH=/app

# =========================
# DEFAULT COMMAND
# =========================
CMD ["python"]