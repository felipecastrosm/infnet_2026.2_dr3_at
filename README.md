# Análise de Partidas de Futebol com FastAPI, LangChain e Streamlit

Aplicação que usa os dados abertos do StatsBomb para analisar partidas de futebol. A partir do ID de uma partida, ela identifica os eventos principais, monta perfis de jogadores e usa um modelo de linguagem (LLM) executado localmente com o Ollama para gerar sumarizações, narrações e responder perguntas sobre o jogo.

O projeto tem duas versões independentes que cobrem as mesmas funcionalidades:

1. **FastAPI + LLM:** API com endpoints de sumarização, perfil de jogador, narração, eventos, comparação e agente.
2. **Streamlit + LangChain:** interface interativa com filtros, gráficos, comparação de jogadores e um agente ReAct com ferramentas.

## Objetivo e funcionalidades

**Objetivo:** transformar os dados brutos de eventos de uma partida (passes, finalizações, desarmes, cartões etc.) em informação fácil de consumir, tanto por outros sistemas (API) quanto por pessoas (interface).

**Funcionalidades:**

- **Perfil de jogador:** estatísticas detalhadas (passes, finalizações, desarmes, minutos jogados e outras) e análise do desempenho feita pelo LLM.
- **Sumarização de eventos:** texto descritivo com o resultado e os destaques da partida.
- **Narração personalizada:** narração nos estilos formal, humorístico ou técnico.
- **Agente ReAct:** perguntas em linguagem natural, como "Quem deu mais passes na partida?" e "Qual jogador teve mais finalizações no primeiro tempo?".
- **Exploração dos dados:** filtros de eventos, gráficos, ranking de jogadores e comparação entre dois jogadores.

## Solução

```mermaid
flowchart LR
    U[Usuário] --> S[Streamlit app.py]
    C[Cliente HTTP] -->|JSON| F[FastAPI]
    F -->|validação Pydantic| R[routes.py]
    S --> D
    R --> D[data.py StatsBombPy]
    D --> E[stats.py eventos e estatísticas]
    E --> L[services.py prompt, ChatOllama e parser]
    E --> A[agent.py AgentExecutor ReAct]
    A --> T[tools.py ferramentas]
    T --> E
    L --> O[(Ollama qwen2.5:14b)]
    A --> O
```

- **StatsBombPy:** fornece os eventos da partida. A função `get_match_data(match_id)` retorna os dados brutos, e `load_events(match_id)` retorna os eventos em um DataFrame com cache.
- **stats.py:** calcula placar, eventos principais, minutos jogados, perfis, rankings e comparações. Todos os números são calculados em Python, e não pelo modelo.
- **LangChain:** monta os prompts, chama o modelo e extrai o texto da resposta (`prompt | ChatOllama | StrOutputParser`).
- **Ollama:** executa o modelo `qwen2.5:14b` na própria máquina, sem chave de API e sem custo.
- **FastAPI e Streamlit:** usam os mesmos módulos, mas funcionam de forma independente.

### LLM e engenharia de prompt

O modelo padrão é o `qwen2.5:14b`, escolhido por seguir bem instruções em português e o formato ReAct. Nos testes, o `qwen2.5:7b` também funcionou, mas errou detalhes com mais frequência, como a ordem dos lances na narração e a interpretação de comparações. O modelo pode ser trocado pela variável `OLLAMA_MODEL`. As cadeias do LangChain são criadas uma única vez (`get_chain` com `lru_cache`) e o `InMemoryCache` responde pedidos repetidos sem chamar o modelo de novo.

Técnicas de engenharia de prompt aplicadas:

- **Papel definido:** o modelo atua como analista de futebol de um portal esportivo.
- **Restrições explícitas:** usar somente os fatos fornecidos e não citar estádio, técnicos ou números que não estejam nos dados.
- **Exemplo no prompt (few-shot):** a sumarização e o agente recebem um exemplo do formato esperado.
- **Estrutura da resposta:** tamanho e ordem do texto definidos (abertura, lances em ordem cronológica e encerramento).
- **Contexto organizado:** placar, eventos em ordem cronológica com o placar após cada gol, lista de autores de gols e estatísticas dos times.
- **Temperatura por tarefa:** 0,1 na sumarização, 0,2 na narração formal, 0,3 na técnica e na análise do jogador, 0,6 na humorística e 0 no agente.
- **Análise orientada pela posição:** o perfil avalia defensores e atacantes por estatísticas diferentes.

### Ferramentas do agente

| Nome | Função | Entrada |
|------|--------|---------|
| `informacoes_partida` | Placar, gols com autores e estatísticas dos times | (vazia) |
| `listar_jogadores` | Jogadores que atuaram na partida | (vazia) |
| `consultar_eventos` | Eventos específicos por tipo, jogador e período | `Finalização; ; 1` |
| `ranking_jogadores` | Os 5 melhores em uma estatística | `passes` ou `shots; 1` |
| `perfil_jogador` | Perfil completo de um jogador | `Modrić; 2` |
| `comparar_jogadores` | Comparação entre dois jogadores | `Griezmann; Modrić` |

As ferramentas são criadas com o decorador `@tool` do LangChain. O nome e a descrição de cada uma são enviados ao modelo no prompt ReAct, para que ele saiba quando e como usá-las. Nomes de jogadores podem ser escritos sem acento ou de forma parcial, e um nome errado devolve sugestões.

### Raciocínio ReAct

O agente é criado com `create_react_agent` e executado pelo `AgentExecutor`. A cada passo o modelo escreve um `Thought`, escolhe uma `Action` e o respectivo `Action Input`. O executor roda a ferramenta e devolve o resultado como `Observation`. O ciclo se repete até o modelo escrever a `Final Answer`, com limite de 8 iterações. Na interface, as etapas de cada resposta podem ser abertas no painel **Raciocínio do agente**.

### Memória conversacional

Cada sessão tem o seu próprio histórico de mensagens, enviado ao prompt pelo `MessagesPlaceholder("chat_history")`. Assim, o agente entende perguntas de continuação, como "E quantos passes o Pogba acertou?". O histórico guarda as 20 mensagens mais recentes, e o botão **Nova conversa** apaga a memória. Na API, perguntas com o mesmo `session_id` compartilham a memória.

### Tratamento de erros

- Entradas inválidas na API são rejeitadas pelo Pydantic com o código `422`.
- Partida inexistente ou jogador que não atuou retornam `404`, com sugestões de nomes parecidos.
- Falha ao acessar o StatsBomb retorna `502`.
- Erros do Ollama são convertidos em respostas claras: modelo não baixado (`500`), Ollama desligado (`503`), tempo esgotado (`504`) e resposta vazia (`502`).
- Entradas inválidas nas ferramentas viram uma `Observation` explicando o erro, e o agente pode corrigir a entrada.
- Respostas do modelo fora do formato ReAct são tratadas com `handle_parsing_errors`, que pede ao modelo para corrigir o formato.

## Estrutura

```
.
├── app.py               # interface em Streamlit
├── casos_de_uso.py      # execução dos casos de uso com o modelo real
├── src/
│   ├── config.py        # variáveis de ambiente, criação do LLM e mensagens de erro
│   ├── data.py          # integração com a API StatsBombPy
│   ├── stats.py         # eventos principais, placar, perfis, rankings e comparações
│   ├── prompts.py       # prompts da sumarização, narração, análise e agente
│   ├── services.py      # chains do LangChain com ChatOllama
│   ├── tools.py         # ferramentas do agente
│   ├── agent.py         # agente ReAct e memória
│   └── api/
│       ├── main.py      # criação da aplicação e tratamento dos erros
│       ├── models.py    # modelos Pydantic de requisição e resposta
│       └── routes.py    # endpoints da API
├── tests/               # testes automatizados
├── docs/evidencias/     # resultados dos casos de uso e dos testes
├── docs/capturas/       # telas da interface e da documentação da API
├── .env.example
└── requirements.txt
```

## Como executar

Requisitos: Python 3.11 ou superior e o [Ollama](https://ollama.com) instalado e em execução.

Baixe o modelo usado no projeto (cerca de 9 GB, recomendado para máquinas com 16 GB de memória ou mais). Em máquinas com menos memória, use o `qwen2.5:7b` (cerca de 4,7 GB) e altere a variável `OLLAMA_MODEL` no `.env`.

```bash
ollama pull qwen2.5:14b
```

Prepare o ambiente:

```bash
git clone https://github.com/felipecastrosm/infnet_2026.2_dr3_at.git
cd infnet_2026.2_dr3_at
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

O arquivo `.env` define o modelo e o endereço do Ollama:

```
OLLAMA_MODEL=qwen2.5:14b
OLLAMA_BASE_URL=http://localhost:11434
```

Inicie a API (documentação interativa em http://127.0.0.1:8000/docs):

```bash
uvicorn src.api.main:app --reload
```

Inicie a interface (abre em http://localhost:8501):

```bash
streamlit run app.py
```

Os dados das partidas vêm do repositório aberto do StatsBomb e não precisam de cadastro. O perfil de jogador, os eventos e a comparação funcionam mesmo com o Ollama desligado. Apenas a sumarização, a narração, a análise do jogador e o agente usam o LLM.

Para rodar os testes automatizados (não precisam do Ollama nem de internet):

```bash
pytest -v
```

Para executar os casos de uso com o modelo real e salvar a transcrição completa em `docs/evidencias/casos_de_uso_resultados.md`:

```bash
python casos_de_uso.py
```

### Dados brutos de uma partida

```python
from src.data import get_match_data

events = get_match_data(8658)
print(len(events))
```

Os exemplos usam o `match_id` **8658**, a final da Copa do Mundo de 2018 (França 4 x 2 Croácia). Outros IDs podem ser escolhidos na própria interface, pela opção **Por competição**.

## Endpoints

| Método | Rota | Descrição | Usa LLM |
|--------|------|-----------|---------|
| GET | `/` | Verifica se a API está no ar | Não |
| POST | `/match_summary` | Sumarização da partida com placar e eventos principais | Sim |
| POST | `/player_profile` | Perfil detalhado de um jogador, com análise opcional | Opcional |
| POST | `/match_narrative` | Narração no estilo `formal`, `humorous` ou `technical` | Sim |
| POST | `/match_events` | Eventos filtrados por tipo, jogador e período | Não |
| GET | `/players/{match_id}` | Jogadores que atuaram na partida | Não |
| POST | `/compare_players` | Comparação entre dois jogadores | Não |
| POST | `/agent` | Pergunta em linguagem natural ao agente ReAct | Sim |

Validações feitas com Pydantic:

- `match_id` precisa ser um inteiro maior que zero;
- `player_name` precisa ter entre 2 e 100 caracteres, e os espaços nas pontas são removidos;
- `style` só aceita `formal`, `humorous` ou `technical`;
- `period` só aceita valores de 1 a 4;
- `types` só aceita `Gol`, `Gol contra`, `Cartão`, `Substituição`, `Finalização` e `Falta`;
- as respostas também são validadas, por exemplo `pass_accuracy` entre 0 e 100 e contagens sem valores negativos.

## Exemplos de entrada e saída

### Sumarização

```bash
curl -X POST http://127.0.0.1:8000/match_summary \
  -H "Content-Type: application/json" \
  -d '{"match_id": 8658}'
```

Trecho da resposta:

```json
{
  "model": "qwen2.5:14b",
  "match_id": 8658,
  "score": {"home_team": "France", "away_team": "Croatia", "home_goals": 4, "away_goals": 2, "home_penalties": null, "away_penalties": null},
  "main_events": [
    {"minute": 17, "period": 1, "type": "Gol contra", "team": "Croatia", "player": "Mario Mandžukić", "detail": "Gol a favor de France"},
    {"minute": 27, "period": 1, "type": "Gol", "team": "Croatia", "player": "Ivan Perišić", "detail": "Assistência de Domagoj Vida"}
  ],
  "summary": "A França venceu a Croácia por 4 a 2. Os destaques foram os gols de Ivan Perišić, Antoine Griezmann, Paul Pogba, Kylian Mbappé Lottin e um gol contra de Mario Mandžukić. Além disso, houve uma assistência de Lucas Hernández Pi para o gol de Mbappé. N'Golo Kanté recebeu cartão amarelo para a França, enquanto Šime Vrsaljko foi amarelado pela Croácia."
}
```

### Perfil de jogador

```bash
curl -X POST http://127.0.0.1:8000/player_profile \
  -H "Content-Type: application/json" \
  -d '{"match_id": 8658, "player_name": "Mbappé"}'
```

```json
{
  "match_id": 8658,
  "profile": {
    "player": "Kylian Mbappé Lottin",
    "team": "France",
    "position": "Right Midfield",
    "period": null,
    "stats": {
      "minutes_played": 95,
      "passes": 16,
      "completed_passes": 8,
      "pass_accuracy": 50.0,
      "key_passes": 0,
      "assists": 0,
      "shots": 2,
      "shots_on_target": 2,
      "goals": 1,
      "xg": 0.06,
      "successful_dribbles": 3,
      "tackles": 1,
      "tackles_won": 1,
      "interceptions": 0,
      "recoveries": 5,
      "fouls_committed": 0,
      "fouls_won": 1,
      "yellow_cards": 0,
      "red_cards": 0
    }
  },
  "model": null,
  "analysis": null
}
```

Com `"include_analysis": true`, os campos `model` e `analysis` trazem o comentário do LLM sobre o desempenho. Com `"period": 1`, as estatísticas consideram apenas o primeiro tempo.

### Narração

```bash
curl -X POST http://127.0.0.1:8000/match_narrative \
  -H "Content-Type: application/json" \
  -d '{"match_id": 8658, "style": "humorous"}'
```

As narrações completas nos três estilos, geradas com o modelo real, estão em `docs/evidencias/casos_de_uso_resultados.md`.

### Agente

```bash
curl -X POST http://127.0.0.1:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"match_id": 8658, "question": "Quem deu mais passes na partida?"}'
```

```json
{
  "model": "qwen2.5:14b",
  "match_id": 8658,
  "session_id": "api",
  "question": "Quem deu mais passes na partida?",
  "answer": "Marcelo Brozović, da Croácia, deu o maior número de passes na partida, totalizando 99 passes.",
  "steps": [
    {
      "thought": "Preciso verificar quem deu mais passes na partida inteira.",
      "tool": "ranking_jogadores",
      "tool_input": "passes",
      "observation": "Ranking de Passes:\n1. Marcelo Brozović (Croatia): 99\n2. Luka Modrić (Croatia): 77\n3. Šime Vrsaljko (Croatia): 74\n4. Ivan Rakitić (Croatia): 65\n5. Dejan Lovren (Croatia): 64"
    }
  ]
}
```

### Erros

```bash
curl -X POST http://127.0.0.1:8000/player_profile \
  -H "Content-Type: application/json" \
  -d '{"match_id": 8658, "player_name": "Grizman"}'
```

```json
{"detail": "O jogador 'Grizman' não participou desta partida.", "suggestions": ["Antoine Griezmann"]}
```

## Interface Streamlit

- **Seleção da partida:** por ID ou escolhendo competição, temporada e jogo.
- **Resumo e eventos:** sumarização com o LLM, tabela de eventos com filtros por tipo (gols, cartões, substituições, finalizações, faltas), período e time, e gráfico com as estatísticas dos times.
- **Narração:** escolha do estilo e geração do texto.
- **Jogadores:** perfil com as principais estatísticas, análise do LLM, eventos do jogador, ranking em gráfico de barras e tabela interativa com todos os jogadores.
- **Comparação:** dois jogadores lado a lado, com gráfico, tabela e quem leva vantagem em cada estatística.
- **Agente:** chat com o agente ReAct, memória da conversa e exibição das etapas de raciocínio.

| Resumo e eventos | Narração |
|---|---|
| ![Resumo e eventos](docs/capturas/01_resumo_e_eventos.png) | ![Narração](docs/capturas/02_narracao.png) |

| Jogadores | Comparação |
|---|---|
| ![Jogadores](docs/capturas/03_jogadores.png) | ![Comparação](docs/capturas/04_comparacao.png) |

| Agente | Documentação da API (/docs) |
|---|---|
| ![Agente](docs/capturas/05_agente.png) | ![Documentação da API](docs/capturas/06_api_docs.png) |

## Casos de uso testados

O script `casos_de_uso.py` executa, com o modelo real, a sumarização, as três narrações, a análise de um jogador e seis perguntas ao agente na mesma sessão de memória. A transcrição completa, com cada Thought, Action e Observation, está em `docs/evidencias/casos_de_uso_resultados.md`.

| Caso | Pergunta | Ferramenta usada |
|------|----------|------------------|
| UC1 | Quem deu mais passes na partida? | `ranking_jogadores` |
| UC2 | Qual jogador teve mais finalizações no primeiro tempo? | `ranking_jogadores` |
| UC3 | Compare Griezmann e Modrić em desarmes e passes. | `comparar_jogadores` |
| UC4 | Quais cartões foram aplicados e em que minuto? | `consultar_eventos` |
| UC5 | E quantos passes o Pogba acertou no segundo tempo? | `perfil_jogador` |
| UC6 | Quantos gols o Neymar marcou nessa partida? | `consultar_eventos` |

## Testes automatizados

A pasta `tests/` tem 50 testes, todos aprovados. A saída completa está em `docs/evidencias/testes_automatizados.txt`. Os testes usam uma partida simulada e um modelo falso do LangChain, por isso não precisam do Ollama nem de internet.

- **Estatísticas:** placar com gol contra, eventos principais, assistências, minutos jogados com substituição e expulsão, busca de jogadores por nome parcial e sem acento, perfil, ranking e comparação.
- **Ferramentas:** saídas de cada ferramenta e erros devolvidos como `Observation`.
- **Agente:** ciclo Thought, Action e Observation, memória da conversa, sessões separadas, recuperação de resposta fora do formato e conversão de erros do Ollama.
- **API:** respostas dos endpoints, validações do Pydantic (`422`), partida e jogador inexistentes (`404`) e erros do LLM (`500`, `503` e `504`).

## Limitações

- O modelo local é menor que os modelos comerciais e pode omitir ou errar detalhes em textos longos. Por isso os números são sempre calculados em Python e enviados prontos ao modelo, e as etapas do agente ficam visíveis para conferência.
- O histórico do agente fica em memória e é perdido quando a aplicação é reiniciada.
