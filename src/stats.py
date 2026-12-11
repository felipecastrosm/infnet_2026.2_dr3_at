import difflib
import unicodedata

import pandas as pd

EVENT_TYPES = ["Gol", "Gol contra", "Cartão", "Substituição", "Finalização", "Falta"]
MAIN_EVENT_TYPES = ["Gol", "Gol contra", "Cartão", "Substituição"]

PERIOD_NAMES = {1: "1º tempo", 2: "2º tempo", 3: "1º tempo da prorrogação", 4: "2º tempo da prorrogação"}

CARD_NAMES = {"Yellow Card": "Cartão amarelo", "Second Yellow": "Segundo amarelo", "Red Card": "Cartão vermelho"}
SENDING_OFF_CARDS = {"Second Yellow", "Red Card"}

SHOT_OUTCOMES = {
    "Goal": "Gol",
    "Saved": "Defendida",
    "Saved To Post": "Defendida na trave",
    "Saved Off Target": "Defendida",
    "Off T": "Para fora",
    "Wayward": "Sem direção",
    "Blocked": "Bloqueada",
    "Post": "Na trave",
}
SHOTS_ON_TARGET = {"Goal", "Saved", "Saved To Post"}
TACKLES_WON = {"Won", "Success", "Success In Play", "Success Out"}

STAT_LABELS = {
    "minutes_played": "Minutos jogados",
    "passes": "Passes",
    "completed_passes": "Passes certos",
    "pass_accuracy": "Precisão de passes (%)",
    "key_passes": "Passes decisivos",
    "assists": "Assistências",
    "shots": "Finalizações",
    "shots_on_target": "Finalizações no alvo",
    "goals": "Gols",
    "xg": "xG",
    "successful_dribbles": "Dribles certos",
    "tackles": "Desarmes",
    "tackles_won": "Desarmes certos",
    "interceptions": "Interceptações",
    "recoveries": "Recuperações de bola",
    "fouls_committed": "Faltas cometidas",
    "fouls_won": "Faltas sofridas",
    "yellow_cards": "Cartões amarelos",
    "red_cards": "Cartões vermelhos",
}
LOWER_IS_BETTER = {"fouls_committed", "yellow_cards", "red_cards"}


class PlayerNotFoundError(Exception):
    def __init__(self, message: str, suggestions: list[str] | None = None):
        super().__init__(message)
        self.suggestions = suggestions or []


def normalize(text: str) -> str:
    without_accents = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(without_accents.lower().replace("'", "").split())


def _column(events: pd.DataFrame, name: str) -> pd.Series:
    if name in events.columns:
        return events[name]
    return pd.Series(pd.NA, index=events.index, dtype="object")


def _match_events(events: pd.DataFrame, period: int | None = None) -> pd.DataFrame:
    match = events[events["period"] <= 4]
    if period:
        match = match[match["period"] == period]
    return match


def _card(event: pd.Series):
    for column in ["foul_committed_card", "bad_behaviour_card"]:
        value = event.get(column)
        if isinstance(value, str):
            return value
    return None


def get_teams(events: pd.DataFrame) -> list[str]:
    return events[events["type"] == "Starting XI"]["team"].tolist()


def get_score(events: pd.DataFrame) -> dict:
    home_team, away_team = get_teams(events)
    match = _match_events(events)
    goals = match[(match["type"] == "Shot") & (_column(match, "shot_outcome") == "Goal")]["team"].value_counts()
    own_goals = match[match["type"] == "Own Goal For"]["team"].value_counts()
    score = {
        "home_team": home_team,
        "away_team": away_team,
        "home_goals": int(goals.get(home_team, 0) + own_goals.get(home_team, 0)),
        "away_goals": int(goals.get(away_team, 0) + own_goals.get(away_team, 0)),
        "home_penalties": None,
        "away_penalties": None,
    }
    shootout = events[(events["period"] == 5) & (events["type"] == "Shot")]
    if not shootout.empty:
        scored = shootout[_column(shootout, "shot_outcome") == "Goal"]["team"].value_counts()
        score["home_penalties"] = int(scored.get(home_team, 0))
        score["away_penalties"] = int(scored.get(away_team, 0))
    return score


def format_score(score: dict) -> str:
    text = f"{score['home_team']} {score['home_goals']} x {score['away_goals']} {score['away_team']}"
    if score["home_penalties"] is not None:
        text += f" (pênaltis: {score['home_penalties']} x {score['away_penalties']})"
    return text


def _assist_player(events: pd.DataFrame, shot: pd.Series):
    pass_id = shot.get("shot_key_pass_id")
    if not isinstance(pass_id, str):
        return None
    key_pass = events[events["id"] == pass_id]
    return None if key_pass.empty else key_pass.iloc[0]["player"]


def _goal_detail(events: pd.DataFrame, goal: pd.Series) -> str:
    parts = []
    if goal.get("shot_type") == "Penalty":
        parts.append("De pênalti")
    elif goal.get("shot_type") == "Free Kick":
        parts.append("De falta")
    assist = _assist_player(events, goal)
    if assist:
        parts.append(f"Assistência de {assist}")
    return ", ".join(parts)


def _event(row: pd.Series, event_type: str, detail: str) -> dict:
    player = row.get("player")
    return {
        "minute": int(row["minute"]),
        "period": int(row["period"]),
        "type": event_type,
        "team": row["team"],
        "player": player if isinstance(player, str) else None,
        "detail": detail,
    }


def list_events(
    events: pd.DataFrame,
    types: list[str] | None = None,
    player: str | None = None,
    period: int | None = None,
) -> list[dict]:
    types = types or MAIN_EVENT_TYPES
    match = _match_events(events, period)
    if player:
        match = match[match["player"] == player]
    teams = get_teams(events)
    result = []
    for _, row in match.iterrows():
        if row["type"] == "Shot":
            outcome = row.get("shot_outcome")
            if outcome == "Goal" and "Gol" in types:
                result.append(_event(row, "Gol", _goal_detail(events, row)))
            if "Finalização" in types:
                xg = row.get("shot_statsbomb_xg")
                xg = float(xg) if pd.notna(xg) else 0.0
                result.append(_event(row, "Finalização", f"{SHOT_OUTCOMES.get(outcome, outcome)}, xG {xg:.2f}"))
        elif row["type"] == "Own Goal Against" and "Gol contra" in types:
            beneficiary = next((team for team in teams if team != row["team"]), row["team"])
            result.append(_event(row, "Gol contra", f"Gol a favor de {beneficiary}"))
        elif row["type"] == "Substitution" and "Substituição" in types:
            detail = f"Saiu {row['player']}, entrou {row.get('substitution_replacement')}"
            result.append(_event(row, "Substituição", detail))
        if row["type"] == "Foul Committed" and "Falta" in types:
            result.append(_event(row, "Falta", "Falta cometida"))
        card = _card(row)
        if card and "Cartão" in types:
            result.append(_event(row, "Cartão", CARD_NAMES.get(card, card)))
    return result


def get_players(events: pd.DataFrame) -> list[dict]:
    players = []
    for _, row in events[events["type"] == "Starting XI"].iterrows():
        for item in row["tactics"]["lineup"]:
            players.append({"player": _fix_name(item["player"]["name"]), "team": row["team"]})
    for _, row in events[events["type"] == "Substitution"].iterrows():
        players.append({"player": row["substitution_replacement"], "team": row["team"]})
    return players


def _fix_name(name: str) -> str:
    return name.replace("''", "'")


def get_minutes_played(events: pd.DataFrame) -> dict[str, int]:
    match = _match_events(events)
    final_minute = int(match["minute"].max())
    entered = {item["player"]: 0 for item in get_players(events)}
    left = {}
    for _, row in match[match["type"] == "Substitution"].iterrows():
        entered[row["substitution_replacement"]] = int(row["minute"])
        left[row["player"]] = int(row["minute"])
    for _, row in match.iterrows():
        if _card(row) in SENDING_OFF_CARDS:
            left[row["player"]] = int(row["minute"])
    return {player: max(left.get(player, final_minute) - start, 0) for player, start in entered.items()}


def find_player(events: pd.DataFrame, name: str) -> str:
    names = {normalize(item["player"]): item["player"] for item in get_players(events)}
    searched = normalize(name)
    if searched in names:
        return names[searched]
    parts = searched.split()
    found = [player for key, player in names.items() if all(part in key.split() for part in parts)]
    if not found:
        found = [player for key, player in names.items() if searched in key]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise PlayerNotFoundError(f"Mais de um jogador corresponde a '{name}'.", found)
    similar = difflib.get_close_matches(searched, list(names), n=3, cutoff=0.5)
    raise PlayerNotFoundError(f"O jogador '{name}' não participou desta partida.", [names[key] for key in similar])


def _compute_stats(actions: pd.DataFrame, minutes: int) -> dict:
    passes = actions[actions["type"] == "Pass"]
    completed = int(_column(passes, "pass_outcome").isna().sum())
    key_passes = (_column(passes, "pass_shot_assist") == True) | (_column(passes, "pass_goal_assist") == True)
    shots = actions[actions["type"] == "Shot"]
    outcomes = _column(shots, "shot_outcome")
    tackles = actions[(actions["type"] == "Duel") & (_column(actions, "duel_type") == "Tackle")]
    dribbles = actions[actions["type"] == "Dribble"]
    cards = [_card(row) for _, row in actions.iterrows()]
    return {
        "minutes_played": minutes,
        "passes": len(passes),
        "completed_passes": completed,
        "pass_accuracy": round(100 * completed / len(passes), 1) if len(passes) else 0.0,
        "key_passes": int(key_passes.sum()),
        "assists": int((_column(passes, "pass_goal_assist") == True).sum()),
        "shots": len(shots),
        "shots_on_target": int(outcomes.isin(SHOTS_ON_TARGET).sum()),
        "goals": int((outcomes == "Goal").sum()),
        "xg": round(float(_column(shots, "shot_statsbomb_xg").fillna(0).sum()), 2),
        "successful_dribbles": int((_column(dribbles, "dribble_outcome") == "Complete").sum()),
        "tackles": len(tackles),
        "tackles_won": int(_column(tackles, "duel_outcome").isin(TACKLES_WON).sum()),
        "interceptions": int((actions["type"] == "Interception").sum()),
        "recoveries": int((actions["type"] == "Ball Recovery").sum()),
        "fouls_committed": int((actions["type"] == "Foul Committed").sum()),
        "fouls_won": int((actions["type"] == "Foul Won").sum()),
        "yellow_cards": sum(1 for card in cards if card == "Yellow Card"),
        "red_cards": sum(1 for card in cards if card in SENDING_OFF_CARDS),
    }


def get_player_profile(events: pd.DataFrame, name: str, period: int | None = None) -> dict:
    player = find_player(events, name)
    team = next(item["team"] for item in get_players(events) if item["player"] == player)
    actions = _match_events(events, period)
    actions = actions[actions["player"] == player]
    positions = _column(actions, "position").dropna()
    return {
        "player": player,
        "team": team,
        "position": positions.mode().iloc[0] if not positions.empty else None,
        "period": period,
        "stats": _compute_stats(actions, get_minutes_played(events).get(player, 0)),
    }


def players_table(events: pd.DataFrame, period: int | None = None, team: str | None = None) -> pd.DataFrame:
    minutes = get_minutes_played(events)
    match = _match_events(events, period)
    rows = []
    for item in get_players(events):
        if team and normalize(item["team"]) != normalize(team):
            continue
        actions = match[match["player"] == item["player"]]
        rows.append({**item, **_compute_stats(actions, minutes.get(item["player"], 0))})
    return pd.DataFrame(rows)


def rank_players(
    events: pd.DataFrame,
    stat: str,
    period: int | None = None,
    team: str | None = None,
    limit: int = 5,
) -> list[dict]:
    if stat not in STAT_LABELS:
        raise ValueError(f"Estatística inválida. Use uma destas: {', '.join(STAT_LABELS)}.")
    table = players_table(events, period, team)
    if table.empty:
        return []
    table = table.sort_values(stat, ascending=False).head(limit)
    return table[["player", "team", stat]].rename(columns={stat: "value"}).to_dict("records")


def compare_players(events: pd.DataFrame, name_a: str, name_b: str, period: int | None = None) -> dict:
    profile_a = get_player_profile(events, name_a, period)
    profile_b = get_player_profile(events, name_b, period)
    advantages = {}
    for stat in STAT_LABELS:
        value_a, value_b = profile_a["stats"][stat], profile_b["stats"][stat]
        if value_a == value_b:
            advantages[stat] = "empate"
            continue
        a_is_better = value_a < value_b if stat in LOWER_IS_BETTER else value_a > value_b
        advantages[stat] = profile_a["player"] if a_is_better else profile_b["player"]
    return {"player_a": profile_a, "player_b": profile_b, "advantages": advantages}


def team_stats(events: pd.DataFrame) -> dict:
    match = _match_events(events)
    result = {}
    for team in get_teams(events):
        stats = _compute_stats(match[match["team"] == team], 0)
        stats.pop("minutes_played")
        result[team] = stats
    return result


def match_overview(events: pd.DataFrame) -> dict:
    return {
        "score": get_score(events),
        "main_events": list_events(events, MAIN_EVENT_TYPES),
        "team_stats": team_stats(events),
    }
