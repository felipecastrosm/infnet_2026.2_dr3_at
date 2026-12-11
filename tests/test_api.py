import httpx
import ollama
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src import services
from src.api import main, routes
from src.data import MatchNotFoundError


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(routes, "load_events", lambda match_id: _load(match_id))
    return TestClient(main.app)


def _load(match_id):
    from tests.conftest import build_events

    if match_id == 999:
        raise MatchNotFoundError("A partida 999 não existe nos dados abertos do StatsBomb.")
    return build_events()


@pytest.fixture
def fake_llm(monkeypatch):
    services.get_chain.cache_clear()
    responses = ["O Time A venceu o Time B por 2 a 1."]
    monkeypatch.setattr(services, "build_llm", lambda temperature: FakeListChatModel(responses=responses))
    yield
    services.get_chain.cache_clear()


def _failing_llm(monkeypatch, error):
    class FailingModel(FakeListChatModel):
        def _call(self, *args, **kwargs):
            raise error

    services.get_chain.cache_clear()
    monkeypatch.setattr(services, "build_llm", lambda temperature: FailingModel(responses=["x"]))


def test_home(client):
    assert client.get("/").status_code == 200


def test_match_summary(client, fake_llm):
    response = client.post("/match_summary", json={"match_id": 1})
    body = response.json()
    assert response.status_code == 200
    assert body["score"]["home_goals"] == 2
    assert body["summary"] == "O Time A venceu o Time B por 2 a 1."
    assert len(body["main_events"]) == 6


def test_player_profile_without_analysis(client):
    response = client.post("/player_profile", json={"match_id": 1, "player_name": "  joao  "})
    body = response.json()
    assert response.status_code == 200
    assert body["profile"]["player"] == "João Silva"
    assert body["profile"]["stats"]["goals"] == 1
    assert body["analysis"] is None


def test_player_profile_with_analysis(client, fake_llm):
    response = client.post("/player_profile", json={"match_id": 1, "player_name": "João", "include_analysis": True})
    assert response.json()["analysis"]


def test_match_narrative(client, fake_llm):
    response = client.post("/match_narrative", json={"match_id": 1, "style": "humorous"})
    assert response.status_code == 200
    assert response.json()["style"] == "humorous"


def test_match_events_filters(client):
    response = client.post("/match_events", json={"match_id": 1, "types": ["Cartão"], "period": 2})
    assert response.json()["total"] == 1


def test_compare_players(client):
    response = client.post("/compare_players", json={"match_id": 1, "player_a": "André", "player_b": "Bruno"})
    assert response.json()["advantages"]["tackles"] == "André Costa"


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/match_summary", {"match_id": 0}),
        ("/player_profile", {"match_id": 1, "player_name": " "}),
        ("/match_narrative", {"match_id": 1, "style": "poetico"}),
        ("/match_events", {"match_id": 1, "types": ["Escanteio"]}),
        ("/player_profile", {"match_id": 1, "player_name": "João", "period": 5}),
    ],
)
def test_invalid_inputs_return_422(client, path, payload):
    assert client.post(path, json=payload).status_code == 422


def test_unknown_match_returns_404(client):
    response = client.post("/player_profile", json={"match_id": 999, "player_name": "João"})
    assert response.status_code == 404


def test_unknown_player_returns_suggestions(client):
    response = client.post("/player_profile", json={"match_id": 1, "player_name": "Joao Silvia"})
    assert response.status_code == 404
    assert "João Silva" in response.json()["suggestions"]


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (ConnectionError("Failed to connect to Ollama"), 503),
        (ollama.ResponseError("model not found", 404), 500),
        (httpx.ReadTimeout("timeout"), 504),
    ],
)
def test_llm_errors_are_converted(client, monkeypatch, error, status_code):
    _failing_llm(monkeypatch, error)
    response = client.post("/match_summary", json={"match_id": 1})
    assert response.status_code == status_code
    assert response.json()["detail"]
    services.get_chain.cache_clear()
