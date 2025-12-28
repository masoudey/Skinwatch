FROM python:3.11-slim
WORKDIR /srv
RUN pip install fastapi uvicorn[standard]
COPY server.py /srv/server.py
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7000"]
