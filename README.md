# collabosm

Control Plane local para o seu Qwen4 no Colab, com gateway OpenAI compatível em
`http://127.0.0.1:3020/v1`. O foco de validação é **L4, Qwen4-35B-A3B e contexto
configurado de 1.048.576 tokens**, usando o Orca Mix-33G exato ou o quant privado W4A16.

A alocação Colab, o runtime, a conexão SSH e a publicação Cloudflare têm controles
independentes. Você pode trocar o modelo e os parâmetros no wizard e aplicar novamente
na mesma VM, preservando downloads e artefatos verificados. **Parar runtime mantém
cobrança da VM; liberar VM encerra a alocação após confirmação remota.**

## Executar

O Control Plane e a CLI Colab rodam no WSL Linux, com a autenticação existente:

```bash
cd /mnt/d/repos/collabosm
uv sync --frozen
uv run --frozen collabosm serve --no-browser
```

Abra `http://127.0.0.1:3020`. O wizard conduz modelo → hardware → memória → políticas
→ revisão. Consulte as GPUs reconhecidas pela CLI e as combinações do catálogo. A
disponibilidade depende da conta e é confirmada ao alocar. Com uma VM existente,
aplicar outro modelo ou ajuste na mesma GPU preserva a VM. Escolher outra GPU pede
confirmação para liberar a alocação atual antes de solicitar a próxima.

A CLI é descoberta no PATH do WSL. Se você tiver mais de uma instalação, use
`COLAB` para escolher o executável. A criação usa
`colab new --gpu ...`, sem nome de sessão. O ID retornado pela CLI é persistido antes
de upload e propagado ao gerenciamento. Erro de bootstrap preserva a VM por padrão;
a opção de liberar somente uma VM criada na operação fica nas preferências.

## Acesso local e público

| Uso | Endereço e credencial |
|---|---|
| Harness local | `http://127.0.0.1:3020/v1`, chave local persistida/copiada no painel |
| Conversa interna | WebUI existente, autenticada pela sessão HttpOnly do painel |
| Publicação opcional | URL Cloudflare e chaves públicas próprias por geração de túnel |
| Agente de operação | [MCP local](docs/MCP.md), com runtime e jobs Bash na VM |

A conversa permanece carregada quando você abre Sessão, Atividade ou Acesso. A resposta
continua chegando em segundo plano. No perfil vLLM, o mesmo processo atende de uma
conversa a várias, com fila e lote dinâmico. Os pedidos compartilham o pool de contexto.
Durante o prefill, o gateway envia comentários SSE periódicos e usa uma janela de
leitura padrão de 60 minutos para a resposta do runtime.

O acesso local usa SSH multiplexado. A chave local é validada e persiste entre sessões.
O gateway injeta a credencial interna do runtime sem exibi-la ao harness. Cloudflare
pode ser ativado/desativado sem recriar a VM; cada novo túnel rotaciona a geração pública.
O painel permite criar/revogar chaves adicionais e revelar o segredo só uma vez.

## Operação e recuperação

- **Alterar configuração** abre o wizard com o perfil da sessão atual.
- **Parar runtime** descarrega somente os processos identificados por PID/início.
- **Reconectar** verifica alocação, SSH, saúde e `/v1/models` autenticado.
- **Liberar VM** só fecha o ledger depois de confirmar ausência do endpoint correto.
- **Falha de inicialização** mantém identidade, arquivos e contabilização para recuperação.

Uploads usam SHA-256 remoto, staging e troca atômica. O bootstrap tem lock e identidade
de perfil, impedindo tentativas concorrentes de iniciar runtimes incompatíveis.
Artefatos de runtime têm URL imutável, tamanho/digest e receipt de instalação; um mirror
Drive por conteúdo pode evitar novos downloads. Não há compilação implícita por VM.

`~/.collabosm` contém chave local, referência de alocação, journal SQLite, ledger,
observações de taxa e heartbeat. Não publicar esses arquivos brutos. O painel distingue
taxa observada de estimativa inicial; o ledger integra taxas por intervalo e não é uma
fatura oficial da conta. Uma taxa agregada com várias VMs não é atribuída a uma só.

## Evidência e limites

A reconstrução e os critérios estão em [RECONSTRUCTION.md](docs/RECONSTRUCTION.md).
Pins, pesquisa de memória e ensaios estão em [RUNTIME_MEMORY.md](docs/RUNTIME_MEMORY.md).
[Comparação de fidelidade e latência na A100 e L4](docs/QWEN4_QUALITY.md) descreve
o ensaio controlado com o mesmo prompt e a mesma revisão de pesos.
Um runtime aceitar `max_model_len=1048576` ou alocar KV não demonstra qualidade/performance
com um milhão de tokens preenchidos: a capacidade efetiva e os ensaios têm registros próprios.

Chat Completions/Responses são encaminhados ao backend; compatibilidade de ferramentas,
visão e continuação por response ID depende do engine. Não anunciar suporte universal.
Resultados antigos de outros modelos, G4/A100 ou contexto menor não validam L4/1M.

## Desenvolvimento

```bash
uv run --frozen ruff check
uv run --frozen pytest
uv run --frozen collabosm recipes check
uv run --frozen collabosm build check-patches
uv build --no-sources
```

[Guia de desenvolvimento](docs/DEVELOPER.md) · [Contribuição](CONTRIBUTING.md) ·
[Regras para agentes](AGENTS.md) · [MCP](docs/MCP.md).

GitHub Actions executa CI automática em PR/push/merge queue, sem dispatch manual,
CUDA ou publicação de releases. Dependências de Actions são fixadas em SHA.
O gate requerido é `Quality & Governance`. Proteção remota com aprovação humana
está proposta para revisão; um arquivo no checkout não ativa essa regra no GitHub.

Fork de [architectds/collabosm](https://github.com/architectds/collabosm).
Estudos: [colab-qwen](https://github.com/ninehills/colab-qwen),
[MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV).
Integração de [CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI) permanece
planejada como serviço opcional do bootstrap/gateway, com pin e contrato próprios.
