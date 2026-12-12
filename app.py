import uuid

import altair as alt
import pandas as pd
import streamlit as st

from src import stats
from src.agent import AgentError, AgentReply, MatchAnalystAgent
from src.config import DEFAULT_MATCH_ID, LLM_ERRORS, MODEL_NAME, llm_error_message
from src.data import DataSourceError, MatchNotFoundError, list_competitions, list_matches, load_events
from src.prompts import NARRATION_STYLES
from src.services import analyze_player, narrate_match, summarize_match

EXAMPLE_QUESTIONS = [
    "Quem deu mais passes na partida?",
    "Qual jogador teve mais finalizações no primeiro tempo?",
    "Compare Griezmann e Modrić em desarmes e passes.",
    "Quais cartões foram aplicados e em que minuto?",
]
PERIOD_OPTIONS = {"Partida inteira": None, **{name: number for number, name in stats.PERIOD_NAMES.items()}}
COLORS = ["#1f4e79", "#c0392b"]

st.set_page_config(page_title="Análise de Partidas", layout="wide")


@st.cache_resource
def load_agent(match_id: int) -> MatchAnalystAgent:
    return MatchAnalystAgent(match_id)


@st.cache_data(show_spinner="Carregando competições...")
def competitions() -> pd.DataFrame:
    return list_competitions()


@st.cache_data(show_spinner="Carregando partidas...")
def matches(competition_id: int, season_id: int) -> pd.DataFrame:
    return list_matches(competition_id, season_id)


@st.cache_data(show_spinner="Gerando sumarização...")
def match_summary(match_id: int) -> str:
    return summarize_match(stats.match_overview(load_events(match_id)))


@st.cache_data(show_spinner="Gerando narração...")
def match_narration(match_id: int, style: str) -> str:
    return narrate_match(stats.match_overview(load_events(match_id)), style)


@st.cache_data(show_spinner="Analisando o jogador...")
def player_analysis(match_id: int, player: str, period: int | None) -> str:
    events = load_events(match_id)
    return analyze_player(stats.get_player_profile(events, player, period), stats.get_score(events))


def run_llm(function, *args) -> str | None:
    try:
        return function(*args)
    except LLM_ERRORS as error:
        st.error(llm_error_message(error))
        return None


def render_steps(reply: AgentReply) -> None:
    if not reply.steps:
        return
    with st.expander(f"Raciocínio do agente ({len(reply.steps)} etapas)"):
        for number, step in enumerate(reply.steps, start=1):
            st.markdown(f"**Etapa {number}**")
            st.markdown(f"**Thought:** {step.thought or '(sem texto)'}")
            st.markdown(f"**Action:** `{step.tool}` com a entrada `{step.tool_input}`")
            st.text(f"Observation:\n{step.observation}")


def select_match() -> int:
    st.sidebar.header("Partida")
    mode = st.sidebar.radio("Como selecionar", ["Por ID", "Por competição"], horizontal=True)
    if mode == "Por ID":
        return int(st.sidebar.number_input("ID da partida", min_value=1, value=DEFAULT_MATCH_ID, step=1))
    try:
        table = competitions()
        labels = (table["competition_name"] + " " + table["season_name"]).tolist()
        index = st.sidebar.selectbox("Competição", range(len(table)), format_func=lambda i: labels[i])
        selected = table.iloc[index]
        games = matches(int(selected["competition_id"]), int(selected["season_id"]))
    except DataSourceError as error:
        st.sidebar.error(str(error))
        return DEFAULT_MATCH_ID
    game_labels = [f"{g.match_date}: {g.home_team} {g.home_score} x {g.away_score} {g.away_team}" for g in games.itertuples()]
    game_index = st.sidebar.selectbox("Jogo", range(len(games)), format_func=lambda i: game_labels[i])
    match_id = int(games.iloc[game_index]["match_id"])
    st.sidebar.caption(f"ID da partida: {match_id}")
    return match_id


def events_table(items: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(items, columns=["minute", "period", "type", "team", "player", "detail"])
    table["period"] = table["period"].map(stats.PERIOD_NAMES)
    return table.rename(
        columns={"minute": "Minuto", "period": "Período", "type": "Tipo", "team": "Time", "player": "Jogador", "detail": "Detalhe"}
    )


def grouped_bar_chart(data: pd.DataFrame, group: str, order: list[str]) -> alt.Chart:
    return alt.Chart(data).mark_bar().encode(
        x=alt.X("Valor:Q"),
        y=alt.Y("Estatística:N", sort=order, title=None),
        yOffset=f"{group}:N",
        color=alt.Color(f"{group}:N", scale=alt.Scale(range=COLORS)),
        tooltip=[group, "Estatística", "Valor"],
    )


def summary_tab(match_id: int, events: pd.DataFrame) -> None:
    st.subheader("Sumarização")
    if st.button("Gerar sumarização com o LLM", type="primary"):
        st.session_state[f"summary_{match_id}"] = run_llm(match_summary, match_id)
    if st.session_state.get(f"summary_{match_id}"):
        st.info(st.session_state[f"summary_{match_id}"])

    st.subheader("Eventos")
    col1, col2, col3 = st.columns([3, 2, 2])
    types = col1.multiselect("Tipos de evento", stats.EVENT_TYPES, default=stats.MAIN_EVENT_TYPES)
    period = PERIOD_OPTIONS[col2.selectbox("Período", list(PERIOD_OPTIONS), key="events_period")]
    teams = col3.multiselect("Times", stats.get_teams(events), default=stats.get_teams(events))
    items = [item for item in stats.list_events(events, types, period=period) if item["team"] in teams] if types else []
    if items:
        st.dataframe(events_table(items), hide_index=True, width="stretch")
    else:
        st.warning("Nenhum evento encontrado com esses filtros.")

    st.subheader("Estatísticas dos times")
    table = pd.DataFrame(stats.team_stats(events))
    table.index = [stats.STAT_LABELS[stat] for stat in table.index]
    default = ["Finalizações", "Finalizações no alvo", "Desarmes", "Interceptações", "Faltas cometidas"]
    selected = st.multiselect("Estatísticas no gráfico", list(table.index), default=default)
    if selected:
        data = table.loc[selected].reset_index(names="Estatística").melt("Estatística", var_name="Time", value_name="Valor")
        st.altair_chart(grouped_bar_chart(data, "Time", selected), width="stretch")
    st.dataframe(table, width="stretch")


def narration_tab(match_id: int) -> None:
    st.subheader("Narração personalizada")
    style = st.radio(
        "Estilo de narração",
        list(NARRATION_STYLES),
        format_func=lambda key: NARRATION_STYLES[key]["name"],
        horizontal=True,
    )
    key = f"narration_{match_id}_{style}"
    if st.button("Gerar narração", type="primary"):
        st.session_state[key] = run_llm(match_narration, match_id, style)
    if st.session_state.get(key):
        st.markdown(st.session_state[key])


def player_metrics(profile: dict) -> None:
    rows = [
        ["minutes_played", "passes", "pass_accuracy", "key_passes", "assists"],
        ["shots", "shots_on_target", "goals", "xg", "successful_dribbles"],
        ["tackles", "interceptions", "recoveries", "fouls_committed", "yellow_cards"],
    ]
    for row in rows:
        for column, stat in zip(st.columns(len(row)), row):
            column.metric(stats.STAT_LABELS[stat], profile["stats"][stat])


def players_tab(match_id: int, events: pd.DataFrame) -> None:
    st.subheader("Perfil de jogador")
    players = stats.get_players(events)
    col1, col2 = st.columns([3, 2])
    index = col1.selectbox("Jogador", range(len(players)), format_func=lambda i: f"{players[i]['player']} ({players[i]['team']})")
    period = PERIOD_OPTIONS[col2.selectbox("Período", list(PERIOD_OPTIONS), key="profile_period")]
    profile = stats.get_player_profile(events, players[index]["player"], period)
    st.markdown(f"**{profile['player']}**, {profile['team']}, posição: {profile['position'] or 'não informada'}")
    player_metrics(profile)

    key = f"analysis_{match_id}_{profile['player']}_{period}"
    if st.button("Gerar análise do desempenho com o LLM"):
        st.session_state[key] = run_llm(player_analysis, match_id, profile["player"], period)
    if st.session_state.get(key):
        st.info(st.session_state[key])

    player_events = stats.list_events(events, stats.EVENT_TYPES, profile["player"], period)
    if player_events:
        with st.expander("Eventos do jogador"):
            st.dataframe(events_table(player_events), hide_index=True, width="stretch")

    st.subheader("Ranking da partida")
    col1, col2, col3 = st.columns(3)
    stat = col1.selectbox("Estatística", list(stats.STAT_LABELS), index=1, format_func=lambda key: stats.STAT_LABELS[key])
    ranking_period = PERIOD_OPTIONS[col2.selectbox("Período", list(PERIOD_OPTIONS), key="ranking_period")]
    team = col3.selectbox("Time", ["Todos"] + stats.get_teams(events))
    table = stats.players_table(events, ranking_period, None if team == "Todos" else team)
    top = table.sort_values(stat, ascending=False).head(10)
    chart = alt.Chart(top).mark_bar().encode(
        x=alt.X(f"{stat}:Q", title=stats.STAT_LABELS[stat]),
        y=alt.Y("player:N", sort="-x", title=None),
        color=alt.Color("team:N", scale=alt.Scale(range=COLORS), title="Time"),
        tooltip=["player", "team", stat],
    )
    st.altair_chart(chart, width="stretch")
    st.dataframe(
        table.rename(columns={"player": "Jogador", "team": "Time", **stats.STAT_LABELS}),
        hide_index=True,
        width="stretch",
    )


def comparison_tab(events: pd.DataFrame) -> None:
    st.subheader("Comparação entre jogadores")
    names = [item["player"] for item in stats.get_players(events)]
    top_passers = stats.players_table(events).sort_values("passes", ascending=False).drop_duplicates("team")
    default_a, default_b = (top_passers["player"].tolist() + names)[:2]
    col1, col2, col3 = st.columns(3)
    player_a = col1.selectbox("Jogador A", names, index=names.index(default_a))
    player_b = col2.selectbox("Jogador B", names, index=names.index(default_b))
    period = PERIOD_OPTIONS[col3.selectbox("Período", list(PERIOD_OPTIONS), key="comparison_period")]
    if player_a == player_b:
        st.warning("Selecione dois jogadores diferentes.")
        return
    comparison = stats.compare_players(events, player_a, player_b, period)
    stats_a, stats_b = comparison["player_a"]["stats"], comparison["player_b"]["stats"]
    table = pd.DataFrame(
        {
            "Estatística": list(stats.STAT_LABELS.values()),
            player_a: [stats_a[stat] for stat in stats.STAT_LABELS],
            player_b: [stats_b[stat] for stat in stats.STAT_LABELS],
            "Vantagem": [comparison["advantages"][stat] for stat in stats.STAT_LABELS],
        }
    )
    advantages = pd.Series(comparison["advantages"]).value_counts()
    col1, col2 = st.columns(2)
    col1.metric(f"Estatísticas em que {player_a} leva vantagem", int(advantages.get(player_a, 0)))
    col2.metric(f"Estatísticas em que {player_b} leva vantagem", int(advantages.get(player_b, 0)))

    default = ["Passes", "Finalizações", "Dribles certos", "Desarmes", "Interceptações", "Recuperações de bola"]
    selected = st.multiselect("Estatísticas no gráfico", table["Estatística"].tolist(), default=default)
    if selected:
        data = table[table["Estatística"].isin(selected)].melt(
            "Estatística", value_vars=[player_a, player_b], var_name="Jogador", value_name="Valor"
        )
        st.altair_chart(grouped_bar_chart(data, "Jogador", selected), width="stretch")
    st.dataframe(table, hide_index=True, width="stretch")


def agent_tab(match_id: int) -> None:
    st.subheader("Pergunte ao agente")
    st.caption("Exemplos: " + " | ".join(EXAMPLE_QUESTIONS))
    agent = load_agent(match_id)
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = {}
    messages = st.session_state.messages.setdefault(match_id, [])
    if st.button("Nova conversa"):
        agent.clear_history(st.session_state.session_id)
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = {}
        st.rerun()

    history = st.container()
    for message in messages:
        with history.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("reply"):
                render_steps(message["reply"])

    if question := st.chat_input("Pergunte sobre a partida"):
        messages.append({"role": "user", "content": question})
        with history.chat_message("user"):
            st.markdown(question)

        with history.chat_message("assistant"):
            with st.spinner("Raciocinando e consultando as ferramentas"):
                try:
                    reply = agent.ask(question, st.session_state.session_id)
                except AgentError as error:
                    messages.pop()
                    st.error(str(error))
                    st.stop()
            st.markdown(reply.answer)
            render_steps(reply)
        messages.append({"role": "assistant", "content": reply.answer, "reply": reply})


match_id = select_match()
st.sidebar.caption(f"Modelo: {MODEL_NAME}")

st.title("Análise de Partidas de Futebol")
try:
    events = load_events(match_id)
except (MatchNotFoundError, DataSourceError) as error:
    st.error(str(error))
    st.stop()

st.markdown(f"<h2 style='text-align:center'>{stats.format_score(stats.get_score(events))}</h2>", unsafe_allow_html=True)
tabs = st.tabs(["Resumo e eventos", "Narração", "Jogadores", "Comparação", "Agente"])
with tabs[0]:
    summary_tab(match_id, events)
with tabs[1]:
    narration_tab(match_id)
with tabs[2]:
    players_tab(match_id, events)
with tabs[3]:
    comparison_tab(events)
with tabs[4]:
    agent_tab(match_id)
