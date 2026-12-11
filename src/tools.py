import difflib

from langchain_core.tools import BaseTool, ToolException, tool

from src import stats
from src.data import load_events


def _split_parts(raw_input: str, size: int) -> list[str | None]:
    parts = [part.strip().strip("\"'") or None for part in raw_input.strip().strip("\"'").split(";")]
    return (parts + [None] * size)[:size]


def _parse_period(text: str | None) -> int | None:
    if not text:
        return None
    normalized = stats.normalize(text)
    if "primeiro" in normalized:
        return 1
    if "segundo" in normalized:
        return 2
    digits = [char for char in normalized if char in "1234"]
    if not digits:
        raise ToolException(f"Período inválido: '{text}'. Use 1, 2, 3 ou 4.")
    return int(digits[0])


def _parse_event_types(text: str | None) -> list[str]:
    if not text or stats.normalize(text) == "todos":
        return stats.EVENT_TYPES
    options = {stats.normalize(event_type): event_type for event_type in stats.EVENT_TYPES}
    found = difflib.get_close_matches(stats.normalize(text), list(options), n=1, cutoff=0.6)
    if not found:
        raise ToolException(f"Tipo de evento inválido: '{text}'. Use um destes: {', '.join(stats.EVENT_TYPES)}.")
    return [options[found[0]]]


def _find_player(events, name: str | None) -> str:
    if not name:
        raise ToolException("Informe o nome do jogador.")
    try:
        return stats.find_player(events, name)
    except stats.PlayerNotFoundError as exc:
        suggestions = f" Sugestões: {', '.join(exc.suggestions)}." if exc.suggestions else ""
        raise ToolException(f"{exc}{suggestions}") from exc


def _period_label(period: int | None) -> str:
    return f" ({stats.PERIOD_NAMES[period]})" if period else ""


def _format_profile(profile: dict) -> str:
    lines = [f"{profile['player']} ({profile['team']}), posição: {profile['position']}{_period_label(profile['period'])}"]
    lines += [f"- {stats.STAT_LABELS[stat]}: {value}" for stat, value in profile["stats"].items()]
    return "\n".join(lines)


def build_tools(match_id: int) -> list[BaseTool]:
    events = load_events(match_id)

    @tool("informacoes_partida")
    def informacoes_partida(entrada: str = "") -> str:
        """Retorna o placar, a lista de gols com os autores e as estatísticas gerais de cada time.
        A entrada pode ser vazia."""
        lines = [f"Placar final: {stats.format_score(stats.get_score(events))}", "Gols:"]
        for goal in stats.list_events(events, ["Gol", "Gol contra"]):
            lines.append(f"- {goal['minute']}': {goal['type']} de {goal['player']} ({goal['team']}) {goal['detail']}".rstrip())
        for team, values in stats.team_stats(events).items():
            items = ", ".join(f"{stats.STAT_LABELS[stat]} {value}" for stat, value in values.items() if stat != "goals")
            lines.append(f"Estatísticas de {team}: {items}")
        return "\n".join(lines)

    @tool("listar_jogadores")
    def listar_jogadores(entrada: str = "") -> str:
        """Lista todos os jogadores que atuaram na partida e seus times. A entrada pode ser vazia."""
        return "\n".join(f"- {item['player']} ({item['team']})" for item in stats.get_players(events))

    @tool("consultar_eventos")
    def consultar_eventos(entrada: str) -> str:
        """Consulta eventos específicos da partida com minuto, time, jogador e detalhe.
        Não serve para contar passes, desarmes ou dribles: para isso use perfil_jogador ou ranking_jogadores.
        Entrada: tipo; jogador; periodo, em que jogador e periodo são opcionais.
        Tipos: Gol, Gol contra, Cartão, Substituição, Finalização, Falta ou todos.
        Exemplos: Gol | Cartão | Finalização; ; 1 | Falta; Kanté"""
        event_type, player, period = _split_parts(entrada, 3)
        player_name = _find_player(events, player) if player else None
        result = stats.list_events(events, _parse_event_types(event_type), player_name, _parse_period(period))
        if not result:
            return "Nenhum evento encontrado com esses filtros."
        return "\n".join(
            f"- {item['minute']}' {stats.PERIOD_NAMES[item['period']]}: {item['type']} de {item['player']} "
            f"({item['team']}) {item['detail']}".rstrip()
            for item in result
        )

    @tool("ranking_jogadores")
    def ranking_jogadores(entrada: str) -> str:
        """Retorna os 5 jogadores com maior valor em uma estatística. Use para perguntas como quem deu mais passes.
        Entrada: estatistica; periodo; time, em que periodo (1 ou 2) e time são opcionais.
        Estatísticas: minutes_played, passes, completed_passes, pass_accuracy, key_passes, assists, shots,
        shots_on_target, goals, xg, successful_dribbles, tackles, tackles_won, interceptions, recoveries,
        fouls_committed, fouls_won, yellow_cards, red_cards.
        Exemplos: passes | shots; 1 | tackles; ; France"""
        stat, period, team = _split_parts(entrada, 3)
        if not stat or stat.lower() not in stats.STAT_LABELS:
            raise ToolException(f"Estatística inválida: '{stat}'. Use uma destas: {', '.join(stats.STAT_LABELS)}.")
        period_number = _parse_period(period)
        ranking = stats.rank_players(events, stat.lower(), period_number, team)
        if not ranking:
            return "Nenhum jogador encontrado com esses filtros."
        title = f"Ranking de {stats.STAT_LABELS[stat.lower()]}{_period_label(period_number)}:"
        lines = [f"{position}. {item['player']} ({item['team']}): {item['value']}" for position, item in enumerate(ranking, 1)]
        return "\n".join([title] + lines)

    @tool("perfil_jogador")
    def perfil_jogador(entrada: str) -> str:
        """Retorna o perfil completo de um jogador: time, posição e todas as estatísticas, como passes, passes certos,
        finalizações, dribles e desarmes. Use para qualquer número de um jogador específico.
        Entrada: nome; periodo, em que periodo é opcional. Exemplos: Mbappé | Modrić; 2"""
        name, period = _split_parts(entrada, 2)
        player = _find_player(events, name)
        return _format_profile(stats.get_player_profile(events, player, _parse_period(period)))

    @tool("comparar_jogadores")
    def comparar_jogadores(entrada: str) -> str:
        """Compara as estatísticas de dois jogadores e indica quem leva vantagem em cada uma.
        Entrada: jogador A; jogador B; periodo, em que periodo é opcional. Exemplo: Griezmann; Modrić"""
        name_a, name_b, period = _split_parts(entrada, 3)
        player_a, player_b = _find_player(events, name_a), _find_player(events, name_b)
        comparison = stats.compare_players(events, player_a, player_b, _parse_period(period))
        stats_a, stats_b = comparison["player_a"]["stats"], comparison["player_b"]["stats"]
        lines = [f"Comparação entre {player_a} e {player_b}{_period_label(_parse_period(period))}:"]
        lines += [
            f"- {label}: {player_a} {stats_a[stat]}, {player_b} {stats_b[stat]} "
            f"(vantagem: {comparison['advantages'][stat]})"
            for stat, label in stats.STAT_LABELS.items()
        ]
        for player in (player_a, player_b, "empate"):
            labels = [stats.STAT_LABELS[stat] for stat, winner in comparison["advantages"].items() if winner == player]
            title = "Empates" if player == "empate" else f"Vantagens de {player}"
            lines.append(f"{title}: {', '.join(labels) or 'nenhuma'}")
        return "\n".join(lines)

    tools = [informacoes_partida, listar_jogadores, consultar_eventos, ranking_jogadores, perfil_jogador, comparar_jogadores]
    for match_tool in tools:
        match_tool.handle_tool_error = True
    return tools
