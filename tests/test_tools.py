import pytest

from src.tools import build_tools


@pytest.fixture
def tools():
    return {match_tool.name: match_tool for match_tool in build_tools(1)}


def test_informacoes_partida_lists_score_and_goals(tools):
    result = tools["informacoes_partida"].invoke("")
    assert "Placar final: Time A 2 x 1 Time B" in result
    assert "Gol contra de Bruno Rocha" in result


def test_consultar_eventos_by_type(tools):
    result = tools["consultar_eventos"].invoke("cartoes")
    assert "Cartão amarelo" in result
    assert "Segundo amarelo" in result


def test_consultar_eventos_by_player_and_period(tools):
    result = tools["consultar_eventos"].invoke("Finalização; Carlos; 1")
    assert "40'" in result
    assert "55'" not in result


def test_ranking_jogadores_by_period(tools):
    result = tools["ranking_jogadores"].invoke("shots; primeiro tempo")
    assert "Ranking de Finalizações (1º tempo):" in result
    assert "1. " in result


def test_perfil_jogador(tools):
    result = tools["perfil_jogador"].invoke("Pedro")
    assert "Pedro Souza (Time A)" in result
    assert "- Passes: 3" in result


def test_comparar_jogadores(tools):
    result = tools["comparar_jogadores"].invoke("André; Bruno")
    assert "Desarmes: André Costa 1, Bruno Rocha 0 (vantagem: André Costa)" in result


@pytest.mark.parametrize(
    ("tool_name", "raw_input", "expected_error"),
    [
        ("ranking_jogadores", "chutes", "Estatística inválida"),
        ("ranking_jogadores", "passes; terceiro", "Período inválido"),
        ("consultar_eventos", "escanteio", "Tipo de evento inválido"),
        ("perfil_jogador", "Ronaldo", "não participou desta partida"),
        ("perfil_jogador", "", "Informe o nome do jogador"),
    ],
)
def test_tools_return_errors_as_observations(tools, tool_name, raw_input, expected_error):
    assert expected_error in tools[tool_name].invoke(raw_input)
