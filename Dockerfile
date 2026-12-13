FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m modeluser
COPY modelguard.py api.py ./
RUN python modelguard.py && chown -R modeluser:modeluser /app
USER modeluser
EXPOSE 8000
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
