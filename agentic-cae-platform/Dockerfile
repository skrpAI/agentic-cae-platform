FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WM_PROJECT_DIR=/usr/share/openfoam \
    FOAM_ETC=/usr/share/openfoam/etc \
    CALCULIX_BIN=/usr/bin/ccx \
    CAE_JOBS_DIR=/workspace/jobs \
    PORT=8000

# Install Open-Source CAE Solvers (CalculiX + OpenFOAM) and OpenGL libs for Gmsh
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    calculix-ccx \
    openfoam \
    libgl1 \
    libglu1-mesa \
    libxrender1 \
    libxcursor1 \
    libxft2 \
    libxinerama1 \
    libgomp1 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt
RUN python3 -m pip install --break-system-packages -r /workspace/requirements.txt

COPY cae_core /workspace/cae_core
COPY web /workspace/web
COPY .agents /workspace/.agents
COPY cae_mcp_server.py cae_api_server.py mcp_config.example.json README.md DEPLOY.md /workspace/
COPY tests /workspace/tests

RUN mkdir -p /workspace/jobs

EXPOSE 8000 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT}/health || exit 1

# Honors $PORT automatically for Google Cloud Run, Railway, Render, and Hugging Face Spaces (PORT=7860)
CMD ["sh", "-c", "uvicorn cae_api_server:app --host 0.0.0.0 --port ${PORT:-8000}"]
