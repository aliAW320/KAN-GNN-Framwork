FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY serve.py report_data.py index.html app.js styles.css ./

USER 10001:10001
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --start-interval=2s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8080/api/experiments', timeout=2).close()"]

CMD ["python", "serve.py", "--host", "0.0.0.0", "--port", "8080", "--reports-dir", "/reports", "--paper-csv", "/reference/paper_results.csv"]
