import json
from functools import lru_cache

from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

from src.config import EmptyResponseError, build_llm
from src.prompts import NARRATION_PROMPT, NARRATION_STYLES, PLAYER_ANALYSIS_PROMPT, SUMMARY_PROMPT
from src.stats import PERIOD_NAMES, STAT_LABELS, format_score

set_llm_cache(InMemoryCache())

SUMMARY_TEMPERATURE = 0.1
ANALYSIS_TEMPERATURE = 0.3
PROMPTS = {"summary": SUMMARY_PROMPT, "narration": NARRATION_PROMPT, "player_analysis": PLAYER_ANALYSIS_PROMPT}


@lru_cache
def get_chain(task: str, temperature: float) -> Runnable:
    return PROMPTS[task] | build_llm(temperature) | StrOutputParser()


def _run(task: str, temperature: float, variables: dict) -> str:
    text = get_chain(task, temperature).invoke(variables).strip()
    if not text:
        raise EmptyResponseError()
    return text


def format_match_data(overview: dict) -> str:
    score = overview["score"]
    home_team, away_team = score["home_team"], score["away_team"]
    goals = {home_team: 0, away_team: 0}
    scorers = {}
    lines = [f"Placar final: {format_score(score)}", "", "Eventos principais em ordem cronológica:"]
    for event in overview["main_events"]:
        period = PERIOD_NAMES.get(event["period"], f"período {event['period']}")
        detail = f" ({event['detail']})" if event["detail"] else ""
        line = f"- {event['minute']}', {period}: {event['type']} de {event['player']} ({event['team']}){detail}"
        if event["type"] in ("Gol", "Gol contra"):
            beneficiary = event["team"]
            if event["type"] == "Gol contra":
                beneficiary = away_team if event["team"] == home_team else home_team
            else:
                scorers[event["player"]] = scorers.get(event["player"], 0) + 1
            goals[beneficiary] += 1
            line += f". Placar após o lance: {home_team} {goals[home_team]} x {goals[away_team]} {away_team}"
        lines.append(line)
    lines += ["", "Autores de gols (sem contar gols contra):"]
    lines += [f"- {player}: {total} gol(s)" for player, total in scorers.items()] or ["- nenhum"]
    lines += ["", "Estatísticas dos times:"]
    for team, values in overview["team_stats"].items():
        items = ", ".join(f"{STAT_LABELS[stat].lower()}: {value}" for stat, value in values.items() if stat != "goals")
        lines.append(f"- {team}: {items}")
    return "\n".join(lines)


def summarize_match(overview: dict) -> str:
    return _run("summary", SUMMARY_TEMPERATURE, {"match_data": format_match_data(overview)})


def narrate_match(overview: dict, style: str) -> str:
    config = NARRATION_STYLES[style]
    variables = {
        "style_name": config["name"],
        "instructions": config["instructions"],
        "match_data": format_match_data(overview),
    }
    return _run("narration", config["temperature"], variables)


def analyze_player(profile: dict, score: dict) -> str:
    stats = {STAT_LABELS[stat]: value for stat, value in profile["stats"].items()}
    variables = {
        "player": profile["player"],
        "team": profile["team"],
        "position": profile["position"] or "não informada",
        "score": format_score(score),
        "stats": json.dumps(stats, ensure_ascii=False, indent=2),
    }
    return _run("player_analysis", ANALYSIS_TEMPERATURE, variables)
