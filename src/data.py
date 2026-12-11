import warnings
from functools import lru_cache

import pandas as pd
import requests
from statsbombpy import sb

warnings.filterwarnings("ignore", module="statsbombpy")


class MatchNotFoundError(Exception):
    pass


class DataSourceError(Exception):
    pass


def _raise_data_error(exc: requests.RequestException, match_id: int | None = None):
    if isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code == 404:
        raise MatchNotFoundError(f"A partida {match_id} não existe nos dados abertos do StatsBomb.") from exc
    raise DataSourceError("Não foi possível acessar os dados do StatsBomb. Verifique a conexão.") from exc


def get_match_data(match_id: int) -> dict:
    try:
        return sb.events(match_id=match_id, fmt="dict")
    except requests.RequestException as exc:
        _raise_data_error(exc, match_id)


def _fix_name(name):
    return name.replace("''", "'") if isinstance(name, str) else name


@lru_cache(maxsize=16)
def load_events(match_id: int) -> pd.DataFrame:
    try:
        events = sb.events(match_id=match_id)
    except requests.RequestException as exc:
        _raise_data_error(exc, match_id)
    for column in ["player", "pass_recipient", "substitution_replacement"]:
        if column in events.columns:
            events[column] = events[column].map(_fix_name)
    return events.sort_values("index").reset_index(drop=True)


@lru_cache(maxsize=1)
def list_competitions() -> pd.DataFrame:
    try:
        competitions = sb.competitions()
    except requests.RequestException as exc:
        _raise_data_error(exc)
    columns = ["competition_id", "season_id", "competition_name", "season_name"]
    return competitions[columns].sort_values(["competition_name", "season_name"]).reset_index(drop=True)


@lru_cache(maxsize=32)
def list_matches(competition_id: int, season_id: int) -> pd.DataFrame:
    try:
        matches = sb.matches(competition_id=competition_id, season_id=season_id)
    except requests.RequestException as exc:
        _raise_data_error(exc)
    columns = ["match_id", "match_date", "home_team", "away_team", "home_score", "away_score", "competition_stage"]
    return matches[columns].sort_values("match_date").reset_index(drop=True)
