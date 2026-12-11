import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.agent import AgentError, MatchAnalystAgent


class RecordingChatModel(FakeListChatModel):
    received_prompts: list = []

    def _record(self, messages):
        self.received_prompts.append("\n".join(str(message.content) for message in messages))

    def _call(self, messages, stop=None, run_manager=None, **kwargs):
        self._record(messages)
        return super()._call(messages, stop=stop, run_manager=run_manager, **kwargs)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self._record(messages)
        yield from super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_agent_reasons_acts_and_observes():
    llm = RecordingChatModel(
        received_prompts=[],
        responses=[
            "Preciso do ranking de finalizações.\nAction: ranking_jogadores\nAction Input: shots",
            "Já tenho os dados.\nFinal Answer: Carlos Melo teve mais finalizações, com 2.",
        ],
    )
    reply = MatchAnalystAgent(1, llm=llm).ask("Quem finalizou mais?", "sessao")

    assert reply.answer == "Carlos Melo teve mais finalizações, com 2."
    assert len(reply.steps) == 1
    assert reply.steps[0].thought == "Preciso do ranking de finalizações."
    assert reply.steps[0].tool == "ranking_jogadores"
    assert "1. Carlos Melo (Time B): 2" in reply.steps[0].observation
    assert "Observation: Ranking de Finalizações" in llm.received_prompts[1]
    assert "Time A 2 x 1 Time B" in llm.received_prompts[0]


def test_agent_remembers_previous_messages():
    llm = RecordingChatModel(
        received_prompts=[],
        responses=[
            "Sem ferramentas.\nFinal Answer: Anotado, você torce para o Time A.",
            "Uso o histórico.\nFinal Answer: Você torce para o Time A.",
        ],
    )
    agent = MatchAnalystAgent(1, llm=llm)
    agent.ask("Eu torço para o Time A.", "sessao")
    agent.ask("Para qual time eu torço?", "sessao")

    assert "Eu torço para o Time A." in llm.received_prompts[1]
    assert len(agent.get_history("sessao")) == 4


def test_sessions_have_isolated_memory():
    llm = RecordingChatModel(
        received_prompts=[],
        responses=["Ok.\nFinal Answer: Anotado.", "Ok.\nFinal Answer: Não sei."],
    )
    agent = MatchAnalystAgent(1, llm=llm)
    agent.ask("Eu torço para o Time A.", "usuario_a")
    agent.ask("Para qual time eu torço?", "usuario_b")

    assert "Eu torço para o Time A." not in llm.received_prompts[1]


def test_clear_history_forgets_conversation():
    llm = RecordingChatModel(received_prompts=[], responses=["Ok.\nFinal Answer: Anotado."])
    agent = MatchAnalystAgent(1, llm=llm)
    agent.ask("Eu torço para o Time A.", "sessao")
    agent.clear_history("sessao")

    assert agent.get_history("sessao") == []


def test_agent_recovers_from_invalid_format():
    llm = RecordingChatModel(
        received_prompts=[],
        responses=["resposta fora do formato", "Corrigindo.\nFinal Answer: Pronto."],
    )
    reply = MatchAnalystAgent(1, llm=llm).ask("Oi", "sessao")

    assert reply.answer == "Pronto."
    assert reply.steps[0].tool == "formato inválido"


def test_agent_observes_tool_errors():
    llm = RecordingChatModel(
        received_prompts=[],
        responses=[
            "Busco o perfil.\nAction: perfil_jogador\nAction Input: Ronaldo",
            "O jogador não atuou.\nFinal Answer: Ronaldo não participou desta partida.",
        ],
    )
    reply = MatchAnalystAgent(1, llm=llm).ask("Como foi o Ronaldo?", "sessao")

    assert "não participou desta partida" in reply.steps[0].observation
    assert reply.answer == "Ronaldo não participou desta partida."


def test_agent_converts_ollama_errors():
    class OfflineModel(FakeListChatModel):
        def _call(self, *args, **kwargs):
            raise ConnectionError("Failed to connect to Ollama")

        def _stream(self, *args, **kwargs):
            raise ConnectionError("Failed to connect to Ollama")

    with pytest.raises(AgentError, match="Ollama"):
        MatchAnalystAgent(1, llm=OfflineModel(responses=["x"])).ask("Quem finalizou mais?", "sessao")


def test_agent_rejects_empty_question():
    agent = MatchAnalystAgent(1, llm=RecordingChatModel(received_prompts=[], responses=["x"]))
    with pytest.raises(AgentError):
        agent.ask("   ", "sessao")
