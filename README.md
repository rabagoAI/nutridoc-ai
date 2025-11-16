# NutriDoc AI

Asistente de IA para consultas regulatorias en complementos nutricionales.

## Instalación

1. Clona el repositorio
2. Crea entorno virtual: `python -m venv venv`
3. Activa: `venv\Scripts\activate` (Windows) o `source venv/bin/activate` (Mac/Linux)
4. Instala dependencias: `pip install -r requirements.txt`
5. Crea archivo `.env` con tu API key de Google:
```
   GOOGLE_API_KEY=tu_api_key_aqui
```
6. Añade PDFs a la carpeta `documentos/`
7. Procesa documentos: `python src/procesar_documentos.py`

## Uso
```bash
# Procesar documentos
python src/procesar_documentos.py

# Probar asistente
python src/asistente_rag.py

# Ejecutar interface web
streamlit run app.py
```