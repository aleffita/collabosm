# MCP local: alocação, runtime e ambiente da VM

O adaptador usa **o SDK oficial Python MCP 2.3.0**, `MCPServer`, schemas de entrada/saída
e annotations de ferramentas. Ele conversa com a instância existente do Control Plane;
não cria outro orquestrador nem abre uma segunda sessão Colab.

Para entrar em um histórico aberto, veja [Gwen e o MCP de conversa](GWEN_LIVE_CHAT.md). O perfil `--chat-only` oferece apenas as quatro ferramentas de participação.

## Conectar o harness

No WSL, com `collabosm serve` em execução:

```bash
uv run --frozen collabosm mcp
```

Exemplo de configuração de um harness iniciado no Windows, usando stdio:

```json
{
  "mcpServers": {
    "collabosm": {
      "command": "wsl.exe",
      "args": ["-d", "Debian", "--", "bash", "-lc",
        "cd /mnt/d/repos/collabosm && uv run --frozen collabosm mcp"]
    }
  }
}
```

Para um harness com Streamable HTTP:

```bash
uv run --frozen collabosm mcp --transport streamable-http --port 3021
```

Endpoint: `http://127.0.0.1:3021/mcp`. Use `Authorization: Bearer <chave local>`.
O processo lê a [chave local fixa](WARM_RUNTIME.md) em `~/.config/collabosm/local-key`. A chave fica fora de argv, schemas e
resultados do MCP. Não há fallback sem autenticação. O binding é somente loopback,
com proteção Host/Origin do SDK. Este transporte pessoal usa bearer pré-configurado;
não anuncia um servidor OAuth público. Cloudflare publica somente a API de inferência,
nunca estas ferramentas de controle/Bash.

## Ferramentas

| Ferramenta | Efeito |
|---|---|
| `session_status` | Estado dos recursos, consumo, memória, modelos e eventos; remove credenciais e logs brutos |
| `runtime_apply` | Modelo + overrides, sem criar receita; preview por padrão, `confirm=true` aplica |
| `runtime_stop` | Encerra somente os processos do runtime; mantém VM, arquivos e cobrança |
| `reconnect` | Reconcilia alocação e gateway autenticado; não aloca GPU |
| `allocation_release` | Exige endpoint esperado; libera somente aquela VM |
| `bash_start` | Executa Bash dentro da VM atual e retorna ID de job |
| `bash_result` | Estado, saída limitada, código de saída e identidade da alocação |
| `bash_cancel` | Cancela o grupo de processos daquele job |
| `publication` | Inicia, rotaciona ou desativa publicação Cloudflare |

Recurso `collabosm://session`: snapshot sem credenciais.

`runtime_apply` aceita IDs de modelo do catálogo, por exemplo
`qwen4-35b-a3b-orca-33g` e `qwen4-35b-a3b-orca-w4a16-vllm`. A GPU existente prevalece
sobre o argumento `gpu`. Sem VM, preview retorna custo/impacto e a aplicação confirmada
aloca e inicia cobrança. O harness deve apresentar esse impacto ao usuário e aplicar
sua política de aprovação. Não há merge entre “parar runtime” e “liberar alocação”.

Exemplo de alteração na mesma L4:

```json
{
  "model": "qwen4-35b-a3b-orca-33g",
  "overrides": {
    "context": 1048576,
    "moe_offload_layers": 40,
    "kv_offload": "gpu",
    "moe_cache_mib": 0,
    "ubatch": 128,
    "drafting": "off",
    "vision": "cpu"
  },
  "confirm": false
}
```

Para ensaios no vLLM, `overrides.prefix_match_unit` recebe um inteiro
positivo em tokens e habilita também o checkpoint de prefixo compartilhado
das camadas recorrentes. Omita o campo para usar a configuração do catálogo.
O vLLM valida se a unidade divide os blocos dos grupos de cache do modelo.
Para comparar dois ensaios, envie os mesmos overrides de contexto, memória,
visão e drafting em ambos os pedidos e confira o preview antes de aplicar.
[Regras de alinhamento no vLLM pinado](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/docs/features/automatic_prefix_caching.md#hybrid-mamba-models).

Com vLLM e `drafting` definido como `mtp`, `overrides.draft_model` pode
apontar para um diretório absoluto já preparado na VM. O diretório contém
o `config.json` e os pesos do drafter. O preview mostra a fonte de MTP
efetiva e preserva a seleção do modelo-alvo e de `spec_tokens`. Quando o
campo é omitido, o catálogo fornece os pesos MTP. Registre a revisão e
o hash do drafter ao comparar variantes.
[Configuração especulativa no vLLM pinado](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/config/speculative.py).

## Contrato de execução

Bash tem acesso **root à VM**, conforme a finalidade desta integração. O ambiente não
é um sandbox contra o próprio agente. Autorize o MCP apenas no harness confiável.
Não imprimir tokens, arquivos de credenciais ou ambientes completos. A redação da chave
interna na telemetria é proteção adicional, não isolamento contra comandos arbitrários.

Um job captura session ID e endpoint. Início, leitura e cancelamento verificam a alocação
atual e o registro remoto; um ID antigo não é transportado para outra VM. O SSH usado por
jobs tem criação de alocação desabilitada. Não há execução Bash na máquina Windows/WSL.

O supervisor remoto preserva estado em `/content/.collabosm/jobs/<id>`, remove o pedido
após leitura, limita a saída retida a 64 KiB e encerra o grupo do comando no timeout
(1–3.600 segundos) ou cancelamento. Estados: `starting`, `running`, `succeeded`, `failed`,
`timed_out`, `cancelled`. A consulta pode prosseguir após reconexão/restart local;
liberar a VM elimina o ambiente efêmero. O journal registra ID e hash do comando,
nunca seu texto ou sua saída. Jobs Bash não são aliases de comandos kernel/Jupyter.

## Validação e evolução

Os testes verificam o contrato real do SDK v2, schemas/annotations, redação, bearer
obrigatório para comandos, ausência de alocação implícita, mudança de hardware recusada,
runtime parado com ledger aberto, timeout e limite de saída. A validação operacional
usa comandos inofensivos na VM alocada e os transportes stdio/HTTP.

O adaptador não implementa um protocolo JSON-RPC próprio. Progress/cancellation de
pedidos de transporte são tratados pelo SDK; jobs Bash possuem consulta/cancelamento
explícitos, pois sobrevivem ao pedido que os criou. Tasks experimentais do protocolo
não são anunciadas como implementadas.

Referências: [SDK oficial v2](https://py.sdk.modelcontextprotocol.io/),
[ferramentas e saídas estruturadas](https://modelcontextprotocol.io/specification/2025-11-25/server/tools),
[MCP na API OpenAI](https://developers.openai.com/api/docs/guides/tools-connectors-mcp).
