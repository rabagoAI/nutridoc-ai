import google.generativeai as genai
from dotenv import load_dotenv
import os

# Cargar variables de entorno
load_dotenv()

# Configurar Gemini
genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))

# Crear modelo - CORRECCIÓN AQUÍ
model = genai.GenerativeModel('gemini-2.5-flash')

# Prueba simple
response = model.generate_content(
    "¿Qué es la vitamina A y por qué es importante en nutrición animal?"
)

print("Respuesta de Gemini:")
print(response.text)