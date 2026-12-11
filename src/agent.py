from dataclasses import dataclass

from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from src.config import LLM_ERRORS, build_llm, llm_error_message
from src.data import load_events
from src.prompts import REACT_PROMPT
from src.stats import format_score, get_score
from src.tools import build_tools

MAX_ITERATIONS = 8
MAX_HISTORY_MESSAGES = 20
PARSING_ERROR_MESSAGE = (
    "Formato inválido. Responda com Thought seguido de Action e Action Input, "
    "ou com Thought seguido de Final Answer."
)
ITERATION_LIMIT_MESSAGE = (
    "Não consegui concluir o raciocínio dentro do limite de etapas. "
    "Tente reformular a pergunta com mais detalhes."
)


class AgentError(Exception):
    pass


@dataclass
class ReasoningStep:
    thought: str
    tool: str
    tool_input: str
    observation: str


@dataclass
class AgentReply:
    answer: str
    steps: list[ReasoningStep]


class MatchAnalystAgent:
    def __init__(self, match_id: int, llm: BaseChatModel | None = None):
        tools = build_tools(match_id)
        prompt = REACT_PROMPT.partial(match=format_score(get_score(load_events(match_id))), match_id=str(match_id))
        react_agent = create_react_agent(llm or build_llm(), tools, prompt)
        self._executor = AgentExecutor(
            agent=react_agent,
            tools=tools,
            max_iterations=MAX_ITERATIONS,
            handle_parsing_errors=PARSING_ERROR_MESSAGE,
            return_intermediate_steps=True,
        )
        self._histories: dict[str, list[BaseMessage]] = {}

    def get_history(self, session_id: str) -> list[BaseMessage]:
        return self._histories.setdefault(session_id, [])

    def clear_history(self, session_id: str) -> None:
        self._histories.pop(session_id, None)

    def ask(self, question: str, session_id: str) -> AgentReply:
        question = question.strip()
        if not question:
            raise AgentError("Digite uma pergunta antes de enviar.")
        history = self.get_history(session_id)
        try:
            result = self._executor.invoke({"input": question, "chat_history": list(history)})
        except LLM_ERRORS as exc:
            raise AgentError(llm_error_message(exc)) from exc

        answer = result["output"]
        if answer.startswith("Agent stopped"):
            answer = ITERATION_LIMIT_MESSAGE
        self._remember(history, question, answer)
        steps = [self._to_step(action, observation) for action, observation in result["intermediate_steps"]]
        return AgentReply(answer=answer, steps=steps)

    @staticmethod
    def _remember(history: list[BaseMessage], question: str, answer: str) -> None:
        history.extend([HumanMessage(question), AIMessage(answer)])
        del history[:-MAX_HISTORY_MESSAGES]

    @staticmethod
    def _to_step(action, observation) -> ReasoningStep:
        thought = action.log.split("For troubleshooting")[0].split("Action:")[0].split("Final Answer:")[0]
        thought = thought.strip().removeprefix("Thought:").strip()
        tool_name = "formato inválido" if action.tool == "_Exception" else action.tool
        return ReasoningStep(
            thought=thought,
            tool=tool_name,
            tool_input=str(action.tool_input),
            observation=str(observation),
        )
