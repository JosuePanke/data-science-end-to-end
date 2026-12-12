FROM python:3.11-slim
WORKDIR /app
COPY servicio/requirements.txt servicio/
RUN pip install --no-cache-dir -r servicio/requirements.txt
COPY modelado/pipeline_proyecto.py modelado/
COPY servicio/api.py servicio/deriva.py servicio/referencia_deriva.json servicio/modelo.joblib servicio/modelo_version.txt servicio/
RUN mkdir monitoreo
EXPOSE 8000
CMD ["uvicorn", "servicio.api:app", "--host", "0.0.0.0", "--port", "8000"]
