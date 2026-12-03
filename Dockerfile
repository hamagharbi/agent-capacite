# Image CPU de l'agent. Construction : docker build -t capagent .
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu  && pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY configs ./configs
COPY tests ./tests
COPY data/raw/abilene-network.txt data/raw/geant-network.txt ./data/raw/
ENTRYPOINT ["python", "-m", "capagent"]
CMD ["--help"]
