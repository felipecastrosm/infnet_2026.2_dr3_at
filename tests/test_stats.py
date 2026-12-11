import pytest

from src import stats


def test_score_counts_own_goals(events):
    score = stats.get_score(events)
    assert (score["home_team"], score["away_team"]) == ("Time A", "Time B")
    assert (score["home_goals"], score["away_goals"]) == (2, 1)
    assert stats.format_score(score) == "Time A 2 x 1 Time B"


def test_main_events_include_goal_with_assist_own_goal_card_and_substitution(events):
    items = stats.list_events(events)
    assert [item["type"] for item in items] == ["Gol", "Cartão", "Gol contra", "Gol", "Substituição", "Cartão"]
    assert items[0]["detail"] == "Assistência de Pedro Souza"
    assert items[2]["detail"] == "Gol a favor de Time A"
    assert items[3]["detail"] == "De pênalti"
    assert items[5]["detail"] == "Segundo amarelo"


def test_events_filter_by_type_player_and_period(events):
    assert len(stats.list_events(events, ["Finalização"])) == 3
    assert len(stats.list_events(events, ["Finalização"], period=1)) == 2
    assert len(stats.list_events(events, ["Falta"], player="André Costa")) == 2


def test_minutes_played_consider_substitution_and_sending_off(events):
    minutes = stats.get_minutes_played(events)
    assert minutes["João Silva"] == 90
    assert minutes["Lucas Lima"] == 60
    assert minutes["Mateus Dias"] == 30
    assert minutes["André Costa"] == 80


@pytest.mark.parametrize("name", ["joao silva", "João", "SILVA", "Joao"])
def test_find_player_accepts_partial_names_without_accents(events, name):
    assert stats.find_player(events, name) == "João Silva"


def test_find_player_suggests_similar_names(events):
    with pytest.raises(stats.PlayerNotFoundError) as error:
        stats.find_player(events, "Joao Silvia")
    assert "João Silva" in error.value.suggestions


def test_player_profile_stats(events):
    profile = stats.get_player_profile(events, "Pedro")
    assert profile["team"] == "Time A"
    assert profile["position"] == "Center Midfield"
    assert profile["stats"]["passes"] == 3
    assert profile["stats"]["completed_passes"] == 2
    assert profile["stats"]["pass_accuracy"] == 66.7
    assert profile["stats"]["assists"] == 1
    assert profile["stats"]["key_passes"] == 1


def test_player_profile_by_period(events):
    assert stats.get_player_profile(events, "Carlos Melo")["stats"]["shots"] == 2
    assert stats.get_player_profile(events, "Carlos Melo", period=1)["stats"]["shots"] == 1


def test_rank_players(events):
    ranking = stats.rank_players(events, "shots")
    assert ranking[0] == {"player": "Carlos Melo", "team": "Time B", "value": 2}


def test_rank_players_rejects_unknown_stat(events):
    with pytest.raises(ValueError):
        stats.rank_players(events, "chutes")


def test_compare_players_treats_fouls_as_lower_is_better(events):
    comparison = stats.compare_players(events, "André Costa", "Bruno Rocha")
    assert comparison["advantages"]["tackles"] == "André Costa"
    assert comparison["advantages"]["fouls_committed"] == "Bruno Rocha"
    assert comparison["advantages"]["passes"] == "empate"
