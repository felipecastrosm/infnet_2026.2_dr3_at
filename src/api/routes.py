from dataclasses import asdict
from functools import lru_cache

from fastapi import APIRouter, Path

from src import stats
from src.agent import MatchAnalystAgent
from src.api.models import (
    AgentRequest,
    AgentResponse,
    ComparisonRequest,
    ComparisonResponse,
    ErrorResponse,
    EventsRequest,
    EventsResponse,
    MatchRequest,
    MatchSummaryResponse,
    MessageResponse,
    NarrationRequest,
    NarrationResponse,
    PlayerProfileRequest,
    PlayerProfileResponse,
    PlayersResponse,
)
from src.config import MODEL_NAME
from src.data import load_events
from src.services import analyze_player, narrate_match, summarize_match

router = APIRouter()

DATA_ERRORS = {404: {"model": ErrorResponse}, 502: {"model": ErrorResponse}}
LLM_ERRORS = {**DATA_ERRORS, 500: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}}


@lru_cache(maxsize=8)
def get_agent(match_id: int) -> MatchAnalystAgent:
    return MatchAnalystAgent(match_id)


@router.get("/", response_model=MessageResponse, tags=["Status"], summary="Verifica se a API está no ar")
def home():
    return MessageResponse(message="API de análise de partidas está no ar. Documentação em /docs")


@router.post(
    "/match_summary",
    response_model=MatchSummaryResponse,
    responses=LLM_ERRORS,
    tags=["Partida"],
    summary="Sumarização da partida",
    description="Identifica os eventos principais (gols, assistências, cartões e substituições) e usa o LLM para gerar um resumo textual.",
)
def match_summary(data: MatchRequest):
    overview = stats.match_overview(load_events(data.match_id))
    return MatchSummaryResponse(
        model=MODEL_NAME,
        match_id=data.match_id,
        score=overview["score"],
        main_events=overview["main_events"],
        summary=summarize_match(overview),
    )


@router.post(
    "/player_profile",
    response_model=PlayerProfileResponse,
    responses=LLM_ERRORS,
    tags=["Jogadores"],
    summary="Perfil detalhado de um jogador",
    description="Retorna passes, finalizações, desarmes, minutos jogados e outras estatísticas. Com include_analysis, o LLM comenta o desempenho.",
)
def player_profile(data: PlayerProfileRequest):
    events = load_events(data.match_id)
    profile = stats.get_player_profile(events, data.player_name, data.period)
    if not data.include_analysis:
        return PlayerProfileResponse(match_id=data.match_id, profile=profile)
    analysis = analyze_player(profile, stats.get_score(events))
    return PlayerProfileResponse(match_id=data.match_id, profile=profile, model=MODEL_NAME, analysis=analysis)


@router.post(
    "/match_narrative",
    response_model=NarrationResponse,
    responses=LLM_ERRORS,
    tags=["Partida"],
    summary="Narração personalizada",
    description="Gera uma narração da partida no estilo formal, humorous (humorístico) ou technical (técnico).",
)
def match_narrative(data: NarrationRequest):
    overview = stats.match_overview(load_events(data.match_id))
    return NarrationResponse(
        model=MODEL_NAME,
        match_id=data.match_id,
        style=data.style,
        narration=narrate_match(overview, data.style),
    )


@router.post(
    "/match_events",
    response_model=EventsResponse,
    responses=DATA_ERRORS,
    tags=["Partida"],
    summary="Eventos da partida com filtros",
    description="Lista os eventos filtrando por tipo, jogador e período.",
)
def match_events(data: EventsRequest):
    events = load_events(data.match_id)
    player = stats.find_player(events, data.player_name) if data.player_name else None
    result = stats.list_events(events, data.types, player, data.period)
    return EventsResponse(match_id=data.match_id, total=len(result), events=result)


@router.get(
    "/players/{match_id}",
    response_model=PlayersResponse,
    responses=DATA_ERRORS,
    tags=["Jogadores"],
    summary="Jogadores da partida",
)
def players(match_id: int = Path(gt=0, description="ID da partida", examples=[8658])):
    return PlayersResponse(match_id=match_id, players=stats.get_players(load_events(match_id)))


@router.post(
    "/compare_players",
    response_model=ComparisonResponse,
    responses=DATA_ERRORS,
    tags=["Jogadores"],
    summary="Comparação entre dois jogadores",
    description="Compara as estatísticas de dois jogadores e indica quem leva vantagem em cada uma.",
)
def compare_players(data: ComparisonRequest):
    comparison = stats.compare_players(load_events(data.match_id), data.player_a, data.player_b, data.period)
    return ComparisonResponse(match_id=data.match_id, **comparison)


@router.post(
    "/agent",
    response_model=AgentResponse,
    responses=LLM_ERRORS,
    tags=["Agente"],
    summary="Pergunta ao agente ReAct",
    description="O agente usa ferramentas de consulta aos dados da partida para responder perguntas em linguagem natural. Perguntas com o mesmo session_id compartilham a memória da conversa.",
)
def agent(data: AgentRequest):
    reply = get_agent(data.match_id).ask(data.question, data.session_id)
    return AgentResponse(
        model=MODEL_NAME,
        match_id=data.match_id,
        session_id=data.session_id,
        question=data.question,
        answer=reply.answer,
        steps=[asdict(step) for step in reply.steps],
    )
