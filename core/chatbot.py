import os
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from core.rag_system import RAGSystem

class Chatbot:
    def __init__(self, rag_system: RAGSystem, model_name: str = "gpt-4o", temperature: float = 0.0):
        self.rag_system = rag_system
        # Configurar el modelo de OpenAI
        self.llm = ChatOpenAI(model=model_name, temperature=temperature)
        # Mantener el historial de la conversación durante la sesión
        self.history: List[BaseMessage] = []

    def _get_standalone_query(self, query: str) -> str:
        """
        Reformular la consulta del usuario basándose en el historial de chat para hacerla independiente.
        Esto permite resolver pronombres y referencias cruzadas en el retrieval.
        """
        if not self.history:
            return query

        # Convertir el historial a texto estructurado
        history_text = ""
        for msg in self.history:
            role = "Usuario" if isinstance(msg, HumanMessage) else "Asistente"
            history_text += f"{role}: {msg.content}\n"

        prompt = (
            "Dado el siguiente historial de conversación y una nueva pregunta del usuario, "
            "reformula la pregunta para que sea una pregunta independiente y clara en español, "
            "apta para buscar en una base de datos de documentos de la empresa.\n"
            "NO respondas a la pregunta, solo devuelve la pregunta reformulada.\n\n"
            f"Historial de conversación:\n{history_text}\n"
            f"Nueva pregunta del usuario: {query}\n\n"
            "Pregunta independiente reformulada:"
        )

        try:
            response = self.llm.invoke(prompt)
            standalone = response.content.strip()
            return standalone if standalone else query
        except Exception:
            # En caso de error de conexión o API, usar la consulta original
            return query

    def ask(self, query: str) -> Dict[str, Any]:
        """
        Flujo completo: Consulta -> Retrieval -> Generación -> Respuesta.
        """
        # 1. Reformular la pregunta para el retrieval si hay historial
        standalone_query = self._get_standalone_query(query)

        # 2. Retrieval: obtener los fragmentos más relevantes
        relevant_docs = self.rag_system.retrieve_context(standalone_query)
        
        # Unir el contenido de los documentos recuperados
        context_text = "\n\n---\n\n".join([doc.page_content for doc in relevant_docs])

        # 3. Prompt de generación restrictivo
        system_prompt = (
            "Eres un asistente virtual inteligente corporativo para TechNova Solutions S.A.\n"
            "Tu único propósito es responder a las preguntas del usuario basándote únicamente en el contexto proporcionado a continuación.\n\n"
            "CONTEXTO CORPORATIVO DISPONIBLE:\n"
            f"{context_text}\n\n"
            "REGLAS CRÍTICAS DE COMPORTAMIENTO:\n"
            "1. Responde utilizando ÚNICAMENTE la información provista en el contexto corporativo anterior.\n"
            "2. Si el contexto no contiene la información suficiente para responder de forma veraz y exacta, "
            "debes decir de manera amable y estricta: 'Lo siento, pero no tengo información sobre eso en los documentos de la empresa.'\n"
            "3. Bajo ninguna circunstancia inventes información ni utilices conocimientos externos al contexto "
            "proporcionado para responder (por ejemplo, hechos generales de cultura, países, ciencias o programación que no estén descritos aquí).\n"
            "4. Puedes apoyarte en el historial de chat para mantener la coherencia de la conversación, pero tu respuesta "
            "sigue limitada estrictamente al contexto corporativo disponible.\n"
            "5. Mantén un tono profesional, educado, claro y servicial."
        )

        # Construir la lista de mensajes
        messages = [
            SystemMessage(content=system_prompt)
        ]
        # Añadir historial de conversación
        messages.extend(self.history)
        # Añadir pregunta actual del usuario
        messages.append(HumanMessage(content=query))

        # 4. Generación: obtener respuesta del LLM
        response = self.llm.invoke(messages)
        response_content = response.content.strip()

        # Guardar en el historial la interacción actual
        self.history.append(HumanMessage(content=query))
        self.history.append(AIMessage(content=response_content))

        # Retornar respuesta y fragmentos recuperados para trazabilidad
        return {
            "query": query,
            "standalone_query": standalone_query,
            "response": response_content,
            "sources": [
                {
                    "source": os.path.basename(doc.metadata.get("source", "desconocido")),
                    "content": doc.page_content[:100] + "..."
                } for doc in relevant_docs
            ]
        }

    def clear_history(self):
        """Limpia el historial de conversación."""
        self.history = []
