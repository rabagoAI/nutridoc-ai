import os
import time
from pypdf import PdfReader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

def dividir_texto_simple(texto, chunk_size=1000, chunk_overlap=200):
    """Divide texto en fragmentos"""
    chunks = []
    start = 0
    texto_len = len(texto)
    
    while start < texto_len:
        end = min(start + chunk_size, texto_len)
        chunk = texto[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start = end - chunk_overlap
        if start >= texto_len:
            break
    
    return chunks

def procesar_documentos():
    """Procesa todos los PDFs y crea la base de datos vectorial"""
    
    print("🔄 Iniciando procesamiento de documentos...")
    
    carpeta_docs = "documentos"
    
    if not os.path.exists(carpeta_docs):
        print(f"❌ La carpeta '{carpeta_docs}' no existe.")
        return
    
    archivos_pdf = [f for f in os.listdir(carpeta_docs) if f.endswith('.pdf')]
    
    if not archivos_pdf:
        print("❌ No se encontraron archivos PDF")
        return
    
    print(f"📄 Encontrados {len(archivos_pdf)} archivos PDF:")
    for archivo in archivos_pdf:
        print(f"   • {archivo}")
    
    # Procesar PDFs - LÍMITE DE PÁGINAS
    todos_los_chunks = []
    total_paginas = 0
    LIMITE_PAGINAS = 20  # PROCESAR SOLO LAS PRIMERAS 20 PÁGINAS
    
    for archivo in archivos_pdf:
        ruta = os.path.join(carpeta_docs, archivo)
        print(f"\n🔄 Procesando: {archivo}")
        
        try:
            reader = PdfReader(ruta)
            num_paginas = len(reader.pages)
            paginas_a_procesar = min(num_paginas, LIMITE_PAGINAS)
            
            print(f"   📄 Total de páginas: {num_paginas}")
            print(f"   ⚙️ Procesando solo las primeras {paginas_a_procesar} páginas")
            
            # Procesar solo las primeras N páginas
            for num_pagina in range(paginas_a_procesar):
                page = reader.pages[num_pagina]
                texto = page.extract_text()
                
                if not texto.strip():
                    continue
                
                # Dividir en chunks
                chunks = dividir_texto_simple(texto, chunk_size=800, chunk_overlap=150)
                
                for i, chunk in enumerate(chunks):
                    chunk_doc = Document(
                        page_content=chunk,
                        metadata={
                            'source': archivo,
                            'page': num_pagina + 1,
                            'chunk': i
                        }
                    )
                    todos_los_chunks.append(chunk_doc)
                
                # Mostrar progreso
                if (num_pagina + 1) % 5 == 0:
                    print(f"   ✅ Procesadas {num_pagina + 1}/{paginas_a_procesar} páginas")
            
            total_paginas += paginas_a_procesar
            print(f"   ✅ Completado: {len(todos_los_chunks)} fragmentos totales hasta ahora")
                    
        except Exception as e:
            print(f"   ⚠️ Error: {e}")
            continue
    
    if not todos_los_chunks:
        print("\n❌ No se pudieron procesar documentos.")
        return
    
    print(f"\n✅ Total de páginas procesadas: {total_paginas}")
    print(f"✅ Total de fragmentos creados: {len(todos_los_chunks)}")
    
    # Crear embeddings con Gemini
    print("\n🔄 Inicializando embeddings de Gemini...")
    
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=os.getenv('GOOGLE_API_KEY')
        )
        print("   ✅ Embeddings inicializados")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return
    
    # Crear base de datos en LOTES PEQUEÑOS
    print("\n🔄 Creando base de datos vectorial en lotes...")
    print(f"   Total de fragmentos: {len(todos_los_chunks)}")
    
    BATCH_SIZE = 10  # Procesar de 10 en 10
    vectorstore = None
    
    try:
        for i in range(0, len(todos_los_chunks), BATCH_SIZE):
            batch = todos_los_chunks[i:i+BATCH_SIZE]
            batch_num = (i // BATCH_SIZE) + 1
            total_batches = (len(todos_los_chunks) + BATCH_SIZE - 1) // BATCH_SIZE
            
            print(f"\n   📦 Lote {batch_num}/{total_batches} ({len(batch)} fragmentos)")
            
            if vectorstore is None:
                # Primer lote: crear la base de datos
                vectorstore = Chroma.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    persist_directory="./chroma_db"
                )
                print(f"   ✅ Base de datos creada con primer lote")
            else:
                # Lotes siguientes: agregar
                vectorstore.add_documents(batch)
                print(f"   ✅ Lote agregado")
            
            # Pequeña pausa para no saturar la API
            time.sleep(1)
        
        print("\n" + "="*70)
        print("✅ ¡BASE DE DATOS CREADA EXITOSAMENTE!")
        print("="*70)
        print(f"📊 Ubicación: ./chroma_db")
        print(f"📊 Archivos procesados: {len(archivos_pdf)}")
        print(f"📊 Páginas procesadas: {total_paginas}")
        print(f"📊 Fragmentos indexados: {len(todos_los_chunks)}")
        print("="*70)
        print("\n✅ Siguiente paso:")
        print("   python src/asistente_rag.py")
        print("="*70)
        
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg or "quota" in error_msg.lower() or "exceeded" in error_msg.lower():
            print("\n" + "="*70)
            print("❌ CUOTA DE GEMINI EXCEDIDA")
            print("="*70)
            print("⏰ Espera 24 horas y vuelve a ejecutar")
            print("="*70)
        else:
            print(f"\n❌ Error: {e}")
        return

if __name__ == "__main__":
    procesar_documentos()