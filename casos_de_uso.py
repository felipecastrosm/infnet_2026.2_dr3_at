import sys
import uuid
from datetime import datetime
from pathlib import Path

from src import stats
from src.agent import AgentError, MatchAnalystAgent
from src.config import DEFAULT_MATCH_ID, LLM_ERRORS, MODEL_NAME, llm_error_message
from src.data import load_events
from src.prompts import NARRATION_STYLES
from src.services import analyze_player, narrate_match, summarize_match

OUTPUT_FILE = Path(__file__).parent / "docs" / "evidencias" / "casos_de_uso_resultados.md"
PLAYER = "Luka Modrić"

USE_CASES = [
    ("UC1: jogador com mais passes", "Quem deu mais passes na partida?"),
    ("UC2: finalizações no primeiro tempo", "Qual jogador teve mais finalizações no primeiro tempo?"),
    ("UC3: comparação entre jogadores", "Compare Griezmann e Modrić em desarmes e passes."),
    ("UC4: consulta de eventos", "Quais cartões foram aplicados e em que minuto?"),
    ("UC5: pergunta de continuação usando a memória", "E quantos passes o Pogba acertou no segundo tempo?"),
    ("UC6: jogador que não atuou", "Quantos gols o Neymar marcou nessa partida?"),
]


def format_case(title: str, question: str, reply) -> str:
    lines = [f"## {title}", "", f"**Pergunta:** {question}", ""]
    for number, step in enumerate(reply.steps, start=1):
        lines += [
            f"**Etapa {number}**",
            "",
            f"- Thought: {step.thought}",
            f"- Action: `{step.tool}`",
            f"- Action Input: `{step.tool_input}`",
            "",
            "```",
            f"Observation: {step.observation}",
            "```",
            "",
        ]
    lines += ["**Resposta final:**", "", reply.answer, ""]
    return "\n".join(lines)


def main() -> int:
    events = load_events(DEFAULT_MATCH_ID)
    overview = stats.match_overview(events)
    sections = [
        "# Resultados dos casos de uso",
        "",
        f"Execução em {datetime.now():%d/%m/%Y %H:%M} com o modelo `{MODEL_NAME}` (Ollama), "
        f"partida {DEFAULT_MATCH_ID}: {stats.format_score(overview['score'])}.",
        "",
    ]
    try:
        print("Gerando sumarização")
        sections += ["## Sumarização (/match_summary)", "", summarize_match(overview), ""]
        for style, config in NARRATION_STYLES.items():
            print(f"Gerando narração {config['name']}")
            sections += [f"## Narração no estilo {config['name']} (/match_narrative)", "", narrate_match(overview, style), ""]
        print(f"Gerando análise de {PLAYER}")
        analysis = analyze_player(stats.get_player_profile(events, PLAYER), overview["score"])
        sections += [f"## Análise do jogador {PLAYER} (/player_profile)", "", analysis, ""]
        agent = MatchAnalystAgent(DEFAULT_MATCH_ID)
    except LLM_ERRORS as error:
        print(llm_error_message(error))
        return 1

    session_id = str(uuid.uuid4())
    sections += ["# Agente ReAct", "", "Todos os casos foram executados na mesma sessão de memória.", ""]
    for title, question in USE_CASES:
        print(f"Executando {title}")
        try:
            reply = agent.ask(question, session_id)
        except AgentError as error:
            print(f"Falha: {error}")
            return 1
        print(reply.answer, "\n")
        sections.append(format_case(title, question, reply))

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text("\n".join(sections), encoding="utf-8")
    print(f"Resultados salvos em {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
