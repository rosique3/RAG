import os
from typing import List
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document

class RAGSystem:
    def __init__(self, documents_dir: str = "documents"):
        self.documents_dir = documents_dir
        # Configurar OpenAIEmbeddings con el modelo text-embedding-3-small
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.vector_store = None
        self.retriever = None
        self.chunks = []

    def load_and_process_documents(self) -> int:
        """
        Carga los documentos markdown de la carpeta especificada,
        los divide en fragmentos y los almacena en el Vector Store en memoria.
        Retorna la cantidad de fragmentos indexados.
        """
        if not os.path.exists(self.documents_dir):
            raise FileNotFoundError(f"El directorio '{self.documents_dir}' no existe.")

        all_documents: List[Document] = []
        
        # Buscar y cargar todos los archivos markdown en la carpeta
        for file in os.listdir(self.documents_dir):
            if file.endswith(".md"):
                file_path = os.path.join(self.documents_dir, file)
                # Cargador de texto básico para archivos markdown
                loader = TextLoader(file_path, encoding="utf-8")
                all_documents.extend(loader.load())

        if not all_documents:
            raise ValueError(f"No se encontraron archivos markdown (.md) en '{self.documents_dir}'.")

        # Configurar el text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Fragmentar los documentos
        self.chunks = text_splitter.split_documents(all_documents)

        # Inicializar InMemoryVectorStore con los fragmentos y embeddings de OpenAI
        self.vector_store = InMemoryVectorStore.from_documents(
            documents=self.chunks,
            embedding=self.embeddings
        )
        
        # Configurar el recuperador
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        
        return len(self.chunks)

    def retrieve_context(self, query: str) -> List[Document]:
        """
        Busca y recupera los fragmentos de texto más relevantes para la consulta dada.
        """
        if not self.retriever:
            raise ValueError("El sistema RAG no ha sido inicializado. Llama a load_and_process_documents() primero.")
        return self.retriever.invoke(query)
