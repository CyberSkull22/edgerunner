FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY edgerunner ./edgerunner
RUN pip install --no-cache-dir .
ENV EDGERUNNER_DATA_DIR=/data
VOLUME /data
EXPOSE 8050
CMD ["edgerunner", "run", "--dashboard", "--host", "0.0.0.0", "--port", "8050"]
