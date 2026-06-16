import os
import sys
from dotenv import load_dotenv

# Asegurar que se puedan usar colores ANSI en terminales Windows antiguas
if sys.platform == "win32":
    os.system("color")

# Códigos de color ANSI para una interfaz premium
BLUE = "\033[94m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
MAGENTA = "\033[95m"
BOLD = "\033[1m"
RESET = "\033[0m"

# Cargar variables de entorno
load_dotenv()

# Verificar API Key
api_key = os.getenv("OPENAI_API_KEY")
if not api_key or "your-openai-api-key" in api_key or api_key.strip() == "":
    print(f"{YELLOW}{BOLD}Aviso:{RESET} No se encontró una API Key válida en el archivo .env.")
    api_key_input = input(f"{CYAN}Introduce tu {BOLD}OPENAI_API_KEY{RESET}{CYAN} para esta sesión (o presiona Enter para salir): {RESET}").strip()
    if not api_key_input:
        print(f"{RED}Operación cancelada. El chatbot requiere de la API Key para funcionar.{RESET}")
        sys.exit(1)
    os.environ["OPENAI_API_KEY"] = api_key_input

# Ahora importamos el núcleo del chatbot después de asegurar que la API Key está configurada
try:
    from core.rag_system import RAGSystem
    from core.chatbot import Chatbot
except ImportError as e:
    print(f"{RED}{BOLD}Error de importación:{RESET} Asegúrate de ejecutar el comando desde la carpeta raíz del proyecto.")
    print(e)
    sys.exit(1)

def main():
    print(f"\n{CYAN}{BOLD}[1/2] Inicializando el Sistema RAG...{RESET}")
    try:
        rag = RAGSystem(documents_dir="documents")
        chunks_count = rag.load_and_process_documents()
        print(f"{GREEN}✓ Sistema RAG cargado con éxito. Se indexaron {BOLD}{chunks_count}{RESET}{GREEN} fragmentos de documentos.{RESET}")
    except FileNotFoundError as fnf:
        print(f"{RED}{BOLD}Error RAG:{RESET} No se encontró la carpeta de documentos. {fnf}{RESET}")
        sys.exit(1)
    except Exception as e:
        print(f"{RED}{BOLD}Error cargando documentos:{RESET} {e}{RESET}")
        sys.exit(1)

    print(f"{CYAN}{BOLD}[2/2] Inicializando el Chatbot (gpt-4o)...{RESET}")
    try:
        chatbot = Chatbot(rag)
        print(f"{GREEN}✓ Chatbot configurado e instanciado correctamente.{RESET}")
    except Exception as e:
        print(f"{RED}{BOLD}Error al inicializar el chatbot:{RESET} {e}{RESET}")
        sys.exit(1)

    # Mensaje de bienvenida corporativo
    print("\n" + "="*70)
    print(f"{BOLD}{MAGENTA}   🤖 BIENVENIDO AL CHATBOT DE SOPORTE INTERNO DE TECHNOVA SOLUTIONS 🤖{RESET}")
    print("="*70)
    print(f"Pregúntame sobre nuestra historia, misión, visión, servicios u horas de trabajo,")
    print(f"beneficios de empleados y código de conducta.")
    print("-"*70)
    print(f"{YELLOW}Comandos especiales:{RESET}")
    print(f"  • {BOLD}/salir{RESET} o {BOLD}quit{RESET}   -> Finalizar el programa.")
    print(f"  • {BOLD}/limpiar{RESET}          -> Borrar el historial de chat actual.")
    print("="*70 + "\n")

    while True:
        try:
            # Entrada del usuario
            user_input = input(f"{BLUE}{BOLD}Tú:{RESET} ").strip()
            
            # Validar entrada vacía
            if not user_input:
                continue

            # Comandos de salida
            if user_input.lower() in ["/salir", "quit", "exit"]:
                print(f"\n{MAGENTA}Gracias por usar el Asistente Corporativo de TechNova Solutions. ¡Hasta pronto! 👋{RESET}\n")
                break

            # Comando de limpieza de historial
            if user_input.lower() == "/limpiar":
                chatbot.clear_history()
                print(f"\n{YELLOW}🧹 El historial de la conversación ha sido limpiado.{RESET}\n")
                continue

            print(f"{CYAN}* Pensando...{RESET}", end="\r")

            # Ejecutar consulta y obtener respuesta
            result = chatbot.ask(user_input)

            # Limpiar el "Pensando..." de la línea
            sys.stdout.write("\033[K")
            
            # Imprimir respuesta
            print(f"{GREEN}{BOLD}Asistente:{RESET} {result['response']}")
            
            # Mostrar fuentes utilizadas de manera discreta
            sources_names = set(source["source"] for source in result["sources"])
            sources_str = ", ".join(sources_names)
            print(f"{YELLOW}{BOLD}Fuentes:{RESET} {sources_str if sources_str else 'Ninguna'}\n")

        except KeyboardInterrupt:
            print(f"\n\n{MAGENTA}Conexión cerrada por el usuario. ¡Hasta pronto! 👋{RESET}\n")
            break
        except Exception as e:
            # Manejar errores comunes de API de OpenAI o conexión de red
            # Limpiar "Pensando..." por si acaso
            sys.stdout.write("\033[K")
            print(f"\n{RED}{BOLD}⚠️ Error de ejecución:{RESET} Ocurrió un problema al procesar tu consulta.")
            print(f"{RED}Detalle: {e}{RESET}\n")

if __name__ == "__main__":
    main()
