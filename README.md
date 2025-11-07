# Implementación de sistema automatizado de gestión documental y selección de currículos (ML) – Municipalidad del Centro Poblado de Colquijirca

## Objetivo
Desarrollar una app funcional que prioriza trámites con **ML** y ordena currículos por **idoneidad**, respetando flujos existentes y simulando **alertas** a ciudadanos.

## Stack
- **Flask + SQLite**
- **scikit-learn** (TF-IDF + Logistic Regression)
- **PyPDF2** (extracción de texto)
- Bootstrap para UI

## Instalación rápida
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
# source .venv/bin/activate

python -m pip install -r requirements.txt
python init_db.py

# Entrenar modelos (segundos)
python ml/train_tramites.py
python ml/train_cv.py

# Ejecutar
python app.py
