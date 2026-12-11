import pandas as pd
import pytest
from langchain_core.globals import set_llm_cache

from src import agent, data, tools

LINEUP_A = ["João Silva", "Pedro Souza", "Lucas Lima"]
LINEUP_B = ["André Costa", "Bruno Rocha", "Carlos Melo"]


def _lineup(names):
    return {"lineup": [{"player": {"name": name}} for name in names]}


def _event(index, minute, period, event_type, team, player=None, **extra):
    return {"id": f"e{index}", "index": index, "minute": minute, "period": period, "type": event_type,
            "team": team, "player": player, **extra}


def build_events() -> pd.DataFrame:
    rows = [
        _event(1, 0, 1, "Starting XI", "Time A", tactics=_lineup(LINEUP_A)),
        _event(2, 0, 1, "Starting XI", "Time B", tactics=_lineup(LINEUP_B)),
        _event(3, 5, 1, "Pass", "Time A", "Pedro Souza", position="Center Midfield"),
        _event(4, 6, 1, "Pass", "Time A", "Pedro Souza", position="Center Midfield", pass_goal_assist=True),
        _event(5, 6, 1, "Shot", "Time A", "João Silva", position="Center Forward", shot_outcome="Goal",
               shot_key_pass_id="e4", shot_statsbomb_xg=0.4, shot_type="Open Play"),
        _event(6, 20, 1, "Pass", "Time A", "Pedro Souza", position="Center Midfield", pass_outcome="Incomplete"),
        _event(7, 25, 1, "Foul Committed", "Time B", "André Costa", position="Center Back",
               foul_committed_card="Yellow Card"),
        _event(8, 30, 1, "Own Goal Against", "Time B", "Bruno Rocha", position="Center Back"),
        _event(9, 30, 1, "Own Goal For", "Time A"),
        _event(10, 40, 1, "Shot", "Time B", "Carlos Melo", position="Center Forward", shot_outcome="Saved",
               shot_statsbomb_xg=0.1, shot_type="Open Play"),
        _event(11, 50, 2, "Duel", "Time B", "André Costa", position="Center Back", duel_type="Tackle",
               duel_outcome="Won"),
        _event(12, 55, 2, "Shot", "Time B", "Carlos Melo", position="Center Forward", shot_outcome="Goal",
               shot_statsbomb_xg=0.76, shot_type="Penalty"),
        _event(13, 60, 2, "Substitution", "Time A", "Lucas Lima", position="Left Wing",
               substitution_replacement="Mateus Dias"),
        _event(14, 70, 2, "Dribble", "Time A", "Mateus Dias", position="Left Wing", dribble_outcome="Complete"),
        _event(15, 80, 2, "Foul Committed", "Time B", "André Costa", position="Center Back",
               foul_committed_card="Second Yellow"),
        _event(16, 90, 2, "Half End", "Time A"),
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def events():
    return build_events()


@pytest.fixture(autouse=True)
def offline_events(monkeypatch):
    fake = build_events()
    monkeypatch.setattr(data, "load_events", lambda match_id: fake)
    monkeypatch.setattr(tools, "load_events", lambda match_id: fake)
    monkeypatch.setattr(agent, "load_events", lambda match_id: fake)


@pytest.fixture(autouse=True)
def without_llm_cache():
    set_llm_cache(None)
