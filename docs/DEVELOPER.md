# Desenvolvimento do collabosm

Execute servidor/Colab no WSL Linux com `uv sync --frozen`. D: aparece como
`/mnt/d/repos/collabosm`. Git/GitHub CLI do Windows pode operar o mesmo checkout.
Não compartilhar uma venv entre Python Windows e Linux.

Quando o checkout também for usado pelo Python do Windows, coloque a venv
do servidor no filesystem Linux para que o `uv` do Windows não a recrie.
O estado do Colab e a alocação continuam no diretório de estado do servidor.
A [identidade local](WARM_RUNTIME.md) de inferência e MCP é comum a todos os estados do usuário.

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/collabosm-venv"
uv sync --frozen
uv run --frozen collabosm serve
```

## Recursos e transições

| Recurso | Identidade/estado | Fonte |
|---|---|---|
| Alocação | CLI session ID + endpoint; alocada/ausente/incerta | allocation.json + CLI/SDK |
| Runtime | perfil, PID e start ticks; preparação/carregamento/ready/parado/falha | worker + receipt remoto + HTTP autenticado |
| Transporte | master SSH e forward por endpoint | transport.py + probe HTTP |
| Gateway | endereço local e autenticação persistente | server.py + local_access.py |
| Publicação | processos próprios, URL e geração de chaves | publication.py |
| Jobs Bash | UUID + session/endpoint; running/exit/timeout/cancelled | commands.py + supervisor remoto |

A propriedade `lifecycle` do status separa os recursos. O campo legado `stage` continua
para clientes existentes; ele ainda recebe marcos compatíveis de logs dos adapters.
A migração não elimina todo parsing legado. Eventos de identidade e operações são
estruturados e persistidos no SQLite WAL. Não anunciar journal como event sourcing
completo: replay integral e recovery entre todos os pontos de crash ainda exigem trabalho.

`POST /control/runtime/apply` recebe modelo e overrides, resolve o hardware existente e
usa o mesmo provisionador. `POST /control/select` permanece compatível. Com alocação,
primeiro encerra os processos do perfil anterior por receipt/PID/início/grupo; depois
reutiliza os hashes/artefatos/pesos. `runtime/stop` preserva VM e ledger; `stop` libera VM
somente quando a ausência exata foi confirmada. Falha nunca prova fim de cobrança.

Para limitar uma rodada pelo saldo do Colab, informe **Saldo no início da rodada**
e **Limite de consumo** no Control Plane. A API `POST /control/preferences` aceita
os mesmos valores em `budget_start_balance_cu` e `budget_cu`. Nesse modo, o orçamento
compara o saldo inicial com a amostra recente da CLI. O ledger continua guardando
as estimativas de custo de cada sessão. Quando o saldo está indisponível ou antigo,
a API sinaliza `budget_balance_pending` ao iniciar uma operação e aguarda uma
amostra recente para decidir sobre liberação por orçamento.

## Mapa de manutenção

| Fonte | Contrato |
|---|---|
| `control.py`, `lifecycle.py` | Orquestração, ownership, journal, preferências, ready autenticado |
| `colab/client.py`, `colab/cli_bridge.py` | CLI new sem nome; SDK/kernel heartbeat; SSH sem assign |
| `colab/provisioner.py` | Kit por engine, hashes remotos, staging, lock/perfil de bootstrap |
| `transport.py` | Multiplexação, socket/forward por alocação, known_hosts privado |
| `runtime_artifacts.py`, `data/runtime-artifacts.json` | Objetos imutáveis, compatibilidade, receipts e mirror |
| `data/vllm-cu132-py312.lock`, `vm/vllm.sh` | Runtime isolado e wheel/dependências fixadas |
| `credentials.py`, `vm/public_gateway.py`, `vm/publication.py` | Hashes, geração, revogação e publicação independente |
| `ledger.py` | Integração por intervalos; taxa observada com atribuição explícita |
| `commands.py`, `vm/command_runner.py` | Jobs SSH vinculados à VM e saída limitada |
| `mcp_server.py` | SDK oficial v2, stdio/Streamable HTTP e ferramentas tipadas |
| `server.py` | Host/Origin, sessão HttpOnly, proxy HTTP/SSE, APIs e assets |
| `assets/control.js`, `assets/control.css`, `assets/shell.html` | Wizard, sessão, atividade, acesso e conversa |

A API de inferência troca a chave local validada pela credencial interna. O browser usa
cookie HttpOnly/same-site para a WebUI existente. Rotação pública não altera a chave local.
Os comandos VM exigem bearer mesmo com cookie. MCP HTTP tem bearer e binding loopback;
Cloudflare publica apenas `/v1`. Nunca anexar estado bruto/segredos a issues ou receipts.

### Qwen4 no DeepSeek Harness

O gateway local lista `Qwen4` junto com o ID efetivo do Qwen4 em `/v1/models`
e `/models`. O alias é aceito em Chat Completions e Responses. O campo `input`
e a arquitetura refletem a torre visual do runtime ativo. Para o vLLM do
Qwen4, `reasoningEfforts` descreve os níveis aceitos pela API.

O Desktop 0.2.2-rc.5 lê ID, nome e limites na descoberta HTTP. A imagem e o
seletor **Effort** vêm do catálogo do provedor. Em uma rota
`openai-responses` apontada para o gateway local com a torre visual ativa,
o registro em `models` no `cordis.patch.yml` pode usar:

```yaml
- id: Qwen4
  name: Qwen4
  contextWindow: 1048576
  input: [text, image]
  reasoningEfforts:
    off: "none"
    low: low
    high: high
    xhigh: xhigh
```

[Configuração de provedores do DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/providers.md)

## Verificação

```bash
uv sync --frozen
uv run --frozen ruff check
uv run --frozen pytest
uv run --frozen collabosm recipes check
uv run --frozen collabosm build check-patches
for script in src/collabosm/vm/*.sh; do bash -n "$script"; done
uv build --no-sources
```

Testes usam `start_background=False` e dependências falsas; não consultam conta paga.
Suites Bash/Linux são puladas no Windows. CI cobre Linux3.12/3.13 e Windows3.12,
empacotamento e shell. Nenhuma ação compila GPU ou publica releases. `runtime.toml` é
inventário legado de fontes/patches; o contrato executável é o manifesto de artefatos.

## Evidência e limites

[RECONSTRUCTION.md](RECONSTRUCTION.md) descreve o ciclo de vida e o backlog.
[RUNTIME_MEMORY.md](RUNTIME_MEMORY.md) registra pins, hipóteses e resultados por perfil.
[MCP.md](MCP.md) explica integração, confiança e jobs. Outros documentos de sessões,
MEASURED e CONCURRENCY são históricos; seus números não são defaults vivos do produto.
Responses é encaminhado ao backend: isso não implementa retrieval por ID, compact,
continuação ou conversão universal de ferramentas. Testar cada capacidade antes de anunciá-la.
