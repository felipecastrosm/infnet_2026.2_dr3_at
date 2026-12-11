from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

NarrationStyle = Literal["formal", "humorous", "technical"]
EventType = Literal["Gol", "Gol contra", "Cartão", "Substituição", "Finalização", "Falta"]


class MessageResponse(BaseModel):
    message: str


class ErrorResponse(BaseModel):
    detail: str
    suggestions: list[str] = []


class MatchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    match_id: int = Field(gt=0, description="ID da partida nos dados abertos do StatsBomb", examples=[8658])


class PlayerProfileRequest(MatchRequest):
    player_name: str = Field(min_length=2, max_length=100, description="Nome ou parte do nome", examples=["Mbappé"])
    period: int | None = Field(default=None, ge=1, le=4, description="1 e 2 para os tempos normais, 3 e 4 para a prorrogação")
    include_analysis: bool = Field(default=False, description="Gera uma análise do desempenho com o LLM")


class NarrationRequest(MatchRequest):
    style: NarrationStyle = Field(description="Estilo da narração", examples=["humorous"])


class EventsRequest(MatchRequest):
    types: list[EventType] = Field(
        default=["Gol", "Gol contra", "Cartão", "Substituição"],
        min_length=1,
        description="Tipos de evento que devem ser retornados",
    )
    player_name: str | None = Field(default=None, min_length=2, max_length=100, examples=["Griezmann"])
    period: int | None = Field(default=None, ge=1, le=4)


class ComparisonRequest(MatchRequest):
    player_a: str = Field(min_length=2, max_length=100, examples=["Griezmann"])
    player_b: str = Field(min_length=2, max_length=100, examples=["Modrić"])
    period: int | None = Field(default=None, ge=1, le=4)


class AgentRequest(MatchRequest):
    question: str = Field(min_length=3, max_length=500, examples=["Quem deu mais passes na partida?"])
    session_id: str = Field(default="api", min_length=1, max_length=100, description="Conversas com o mesmo ID compartilham a memória")


class Score(BaseModel):
    home_team: str
    away_team: str
    home_goals: int = Field(ge=0)
    away_goals: int = Field(ge=0)
    home_penalties: int | None = Field(default=None, ge=0)
    away_penalties: int | None = Field(default=None, ge=0)


class Event(BaseModel):
    minute: int = Field(ge=0)
    period: int = Field(ge=1, le=4)
    type: EventType
    team: str
    player: str | None
    detail: str


class PlayerStats(BaseModel):
    minutes_played: int = Field(ge=0)
    passes: int = Field(ge=0)
    completed_passes: int = Field(ge=0)
    pass_accuracy: float = Field(ge=0, le=100)
    key_passes: int = Field(ge=0)
    assists: int = Field(ge=0)
    shots: int = Field(ge=0)
    shots_on_target: int = Field(ge=0)
    goals: int = Field(ge=0)
    xg: float = Field(ge=0)
    successful_dribbles: int = Field(ge=0)
    tackles: int = Field(ge=0)
    tackles_won: int = Field(ge=0)
    interceptions: int = Field(ge=0)
    recoveries: int = Field(ge=0)
    fouls_committed: int = Field(ge=0)
    fouls_won: int = Field(ge=0)
    yellow_cards: int = Field(ge=0)
    red_cards: int = Field(ge=0)


class PlayerProfile(BaseModel):
    player: str
    team: str
    position: str | None
    period: int | None
    stats: PlayerStats


class MatchSummaryResponse(BaseModel):
    model: str
    match_id: int
    score: Score
    main_events: list[Event]
    summary: str


class PlayerProfileResponse(BaseModel):
    match_id: int
    profile: PlayerProfile
    model: str | None = None
    analysis: str | None = None


class NarrationResponse(BaseModel):
    model: str
    match_id: int
    style: NarrationStyle
    narration: str


class EventsResponse(BaseModel):
    match_id: int
    total: int
    events: list[Event]


class PlayerSummary(BaseModel):
    player: str
    team: str


class PlayersResponse(BaseModel):
    match_id: int
    players: list[PlayerSummary]


class ComparisonResponse(BaseModel):
    match_id: int
    player_a: PlayerProfile
    player_b: PlayerProfile
    advantages: dict[str, str]


class ReasoningStepResponse(BaseModel):
    thought: str
    tool: str
    tool_input: str
    observation: str


class AgentResponse(BaseModel):
    model: str
    match_id: int
    session_id: str
    question: str
    answer: str
    steps: list[ReasoningStepResponse]
