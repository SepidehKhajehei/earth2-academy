# Serves the Earth2Academy MkDocs site (docs pages + read-only notebook
# rendering). This image is CPU-only and does not run the notebooks — they
# need a GPU environment with requirements-notebooks.txt, see README.md.

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["mkdocs", "serve", "--dev-addr=0.0.0.0:8000"]
