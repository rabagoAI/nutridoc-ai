import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

class NutriDocAI:
    """Asistente de IA para consultas regulatorias en nutrición"""
    
    def __init__(self):
        print("🔄 Inicializando NutriDoc AI...")
        
        # NOTA: Cambia esto según el tipo de embeddings que usaste
        # Si usaste Gemini:
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=os.getenv('GOOGLE_API_KEY')
        )
        
        # Si usaste HuggingFace (descomenta esto y comenta lo de arriba):
        # from langchain_community.embeddings import HuggingFaceEmbeddings
        # self.embeddings = HuggingFaceEmbeddings(
        #     model_name="all-MiniLM-L6-v2",
        #     model_kwargs={'device': 'cpu'}
        # )
        
        # Cargar base de datos vectorial
        if not os.path.exists("./chroma_db"):
            raise FileNotFoundError(
                "No se encontró la base de datos. "
                "Ejecuta primero: python src/procesar_documentos.py"
            )
        
        self.vectorstore = Chroma(
            persist_directory="./chroma_db",
            embedding_function=self.embeddings
        )
        
        # Configurar modelo de lenguaje Gemini
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=os.getenv('GOOGLE_API_KEY'),
            temperature=0.3,
            convert_system_message_to_human=True
        )
        
        # Crear prompt personalizado
        template = """Eres un asistente experto en regulación de complementos nutricionales para animales y humanos.

Usa ÚNICAMENTE la información del siguiente contexto para responder. Si no encuentras la información en el contexto, di claramente que no tienes esa información en la documentación disponible.

Contexto:
{context}

Pregunta: {question}

Instrucciones:
- Responde en español de forma clara y concisa
- Cita las fuentes cuando sea posible (menciona el documento o reglamento)
- Si hay números específicos (límites, dosis), especifícalos con precisión
- Si no estás seguro, indícalo claramente

Respuesta:"""

        PROMPT = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        # Crear cadena RAG
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(
                search_kwargs={"k": 5}
            ),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        print("✅ NutriDoc AI listo para usar")
    
    def consultar(self, pregunta):
        """Realiza una consulta al asistente"""
        
        print(f"\n🔍 Procesando: {pregunta}")
        
        resultado = self.qa_chain.invoke({"query": pregunta})
        
        respuesta = resultado['result']
        fuentes = resultado['source_documents']
        
        return {
            'respuesta': respuesta,
            'fuentes': fuentes
        }

# Función de prueba
def main():
    """Prueba el asistente con consultas de ejemplo"""
    
    try:
        asistente = NutriDocAI()
        
        # Consultas de prueba
        consultas = [
            "¿Qué información hay sobre vitaminas en los documentos?",
            "¿Cuáles son los límites máximos mencionados?",
            "Resume los principales puntos del reglamento"
        ]
        
        for consulta in consultas:
            resultado = asistente.consultar(consulta)
            
            print("\n" + "="*80)
            print(f"PREGUNTA: {consulta}")
            print("="*80)
            print(f"\nRESPUESTA:\n{resultado['respuesta']}")
            print(f"\n📚 Fuentes consultadas: {len(resultado['fuentes'])} documentos")
            print("="*80)
            
    except FileNotFoundError as e:
        print(f"\n❌ {e}")
        print("\n💡 Primero debes procesar los documentos:")
        print("   python src/procesar_documentos.py")

if __name__ == "__main__":
    main()