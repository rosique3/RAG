# Chatbot Inteligente RAG Corporativo - TechNova Solutions

Este proyecto implementa un chatbot de soporte interno utilizando la técnica **RAG (Retrieval-Augmented Generation)** con **LangChain** y **OpenAI**. El sistema carga, fragmenta, y vectoriza documentos corporativos en formato Markdown y los almacena en un Vector Store en memoria (`InMemoryVectorStore`). A partir de esta base de conocimientos, el chatbot responde consultas de los usuarios manteniendo la memoria de la conversación y respondiendo con base exclusiva en la información corporativa proporcionada.

## Estructura del Proyecto

```
├── main.py              # Punto de entrada de la aplicación (Interfaz CLI)
├── documents/
│   ├── documento1.md    # Información general corporativa (historia, servicios, etc.)
│   └── documento2.md    # Políticas internas y procedimientos (horarios, beneficios)
├── core/
│   ├── __init__.py
│   ├── rag_system.py    # Clase RAGSystem (Embeddings, Vector Store, Retrieval)
│   └── chatbot.py       # Clase Chatbot (Lógica de LLM, Prompting y Memoria)
├── requirements.txt     # Dependencias del proyecto
├── .env                 # Variables de entorno (API Key de OpenAI)
└── README.md            # Documentación del proyecto
```

## Requisitos Previos

- **Python 3.9 o superior**
- Una API Key válida de **OpenAI** con acceso al modelo `gpt-4o`.

## Configuración e Instalación

1. **Clonar/Extraer el repositorio** en una carpeta local de tu preferencia.

2. **Crear e inicializar un entorno virtual (Recomendado):**
   ```bash
   python -m venv venv
   # En Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # En Windows (cmd):
   .\venv\Scripts\activate.bat
   # En macOS/Linux:
   source venv/bin/activate
   ```

3. **Instalar las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configurar las variables de entorno:**
   Crea o edita el archivo `.env` en la raíz del proyecto y añade tu API Key de OpenAI:
   ```env
   OPENAI_API_KEY=tu_api_key_aqui
   ```
   *Nota: Si ejecutas la aplicación sin configurar la clave en el archivo `.env`, la interfaz de línea de comandos te pedirá amigablemente que introduzcas la clave al arrancar la aplicación.*

## Uso y Funcionamiento

Ejecuta el archivo `main.py` para iniciar el chatbot interactivo en tu terminal:

```bash
python main.py
```

### Características del CLI:
- **Interacción fluida**: Haz preguntas sobre la empresa y obtén respuestas redactadas con base en los documentos de conocimiento.
- **Trazabilidad de fuentes**: Cada respuesta indica claramente qué archivos markdown (`documento1.md` o `documento2.md`) sirvieron como fuente de información.
- **Mantener Contexto (Memoria)**: El chatbot recuerda los mensajes anteriores, permitiendo realizar preguntas de seguimiento utilizando referencias indirectas.
- **Comandos especiales**:
  - `/limpiar`: Borra el historial de la conversación actual para iniciar un nuevo hilo.
  - `/salir` o `quit`: Sale del programa de forma limpia.

## Detalles Técnicos del Sistema

1. **Embeddings**: Se utiliza la clase `OpenAIEmbeddings` configurada específicamente con el modelo `text-embedding-3-small` para optimizar costes y rendimiento.
2. **Vector Store**: Se utiliza `InMemoryVectorStore` de LangChain, el cual permite la inicialización en memoria y búsquedas de similitud inmediatas sin requerir bases de datos externas adicionales.
3. **Flujo de Retrieval-Augmented Generation (RAG)**:
   - Al recibir una pregunta, el sistema consulta al LLM con el historial del chat para reescribir la pregunta a una consulta independiente limpia.
   - El vector store ejecuta una búsqueda de similitud y recupera los 4 fragmentos más relevantes.
   - Se inyecta la información en un System Prompt restrictivo que instruye al modelo `gpt-4o` a no responder si los fragmentos de conocimiento no contienen la información solicitada.
