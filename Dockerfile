FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install CPU-only PyTorch wheel first for lean container size
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts

RUN pip install --no-deps -e . && \
    pip install numpy pandas scikit-learn pydantic pydantic-settings PyYAML \
                fastapi "uvicorn[standard]" httpx streamlit typer rich

EXPOSE 8000

CMD ["uvicorn", "finguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
