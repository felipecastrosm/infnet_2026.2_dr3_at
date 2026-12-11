from contextlib import asynccontextmanager

import httpx
import ollama
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.agent import AgentError
from src.api.routes import router
from src.config import EmptyResponseError, llm_error_message
from src.data import DataSourceError, MatchNotFoundError
from src.services import SUMMARY_TEMPERATURE, get_chain
from src.stats import PlayerNotFoundError


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_chain("summary", SUMMARY_TEMPERATURE)
    yield


app = FastAPI(
    title="API de Análise de Partidas de Futebol",
    description=(
        "API que usa os dados abertos do StatsBomb e um LLM local (Ollama) para gerar sumarizações, narrações, "
        "perfis de jogadores e responder perguntas sobre uma partida. Use o match_id 8658 "
        "(final da Copa do Mundo de 2018) para testar."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _error(status_code: int, detail: str, suggestions: list[str] | None = None) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail, "suggestions": suggestions or []})


@app.exception_handler(MatchNotFoundError)
async def match_not_found_handler(request: Request, exc: MatchNotFoundError):
    return _error(404, str(exc))


@app.exception_handler(PlayerNotFoundError)
async def player_not_found_handler(request: Request, exc: PlayerNotFoundError):
    return _error(404, str(exc), exc.suggestions)


@app.exception_handler(DataSourceError)
async def data_source_handler(request: Request, exc: DataSourceError):
    return _error(502, str(exc))


@app.exception_handler(ollama.ResponseError)
async def ollama_error_handler(request: Request, exc: ollama.ResponseError):
    return _error(500 if exc.status_code == 404 else 502, llm_error_message(exc))


@app.exception_handler(ConnectionError)
async def connection_handler(request: Request, exc: ConnectionError):
    return _error(503, llm_error_message(exc))


@app.exception_handler(httpx.TimeoutException)
async def timeout_handler(request: Request, exc: httpx.TimeoutException):
    return _error(504, llm_error_message(exc))


@app.exception_handler(httpx.HTTPError)
async def http_error_handler(request: Request, exc: httpx.HTTPError):
    return _error(503, llm_error_message(exc))


@app.exception_handler(EmptyResponseError)
async def empty_response_handler(request: Request, exc: EmptyResponseError):
    return _error(502, llm_error_message(exc))


@app.exception_handler(AgentError)
async def agent_error_handler(request: Request, exc: AgentError):
    return _error(503, str(exc))


app.include_router(router)
