import os

import httpx
import ollama
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()

MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MATCH_ID = 8658


class EmptyResponseError(Exception):
    pass


LLM_ERRORS = (ollama.ResponseError, httpx.HTTPError, ConnectionError, EmptyResponseError)


def build_llm(temperature: float = 0) -> ChatOllama:
    return ChatOllama(model=MODEL_NAME, base_url=OLLAMA_BASE_URL, temperature=temperature, num_ctx=8192)


def llm_error_message(exc: Exception) -> str:
    if isinstance(exc, ollama.ResponseError) and exc.status_code == 404:
        return f"O modelo {MODEL_NAME} não foi encontrado. Baixe com o comando: ollama pull {MODEL_NAME}"
    if isinstance(exc, ollama.ResponseError):
        return f"Erro no Ollama: {exc.error}"
    if isinstance(exc, httpx.TimeoutException):
        return "O modelo demorou demais para responder. Tente novamente."
    if isinstance(exc, EmptyResponseError):
        return "O modelo retornou uma resposta vazia. Tente novamente."
    return "Não foi possível se comunicar com o Ollama. Verifique se ele está em execução (ollama serve)."
