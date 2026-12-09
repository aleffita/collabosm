# collabosm — instruções para agentes

Leia [README.md](README.md), [CONTRIBUTING.md](CONTRIBUTING.md),
[arquitetura/diagnóstico](docs/RECONSTRUCTION.md), [memória e runtimes](docs/RUNTIME_MEMORY.md)
e [MCP](docs/MCP.md). O diagnóstico E1–E16 descreve a base anterior à reconstrução;
verifique o código e os receipts atuais antes de repetir conclusões antigas.

## Operação

1. GPU tem custo desde a alocação. Use autorização explícita vigente, incluindo limites,
   placa/alvo e modelo. A autorização de até40 CU desta reconstrução já permite os ensaios
   e GPUs de manutenção necessários; não exigir nova confirmação para cada perfil dentro
   dela. Não extrapolar essa autorização para trabalhos futuros.
2. Encerre alocações de teste criadas por você e confirme a ausência do endpoint exato.
   Nunca usar `stop --all`, adoção da primeira GPU ou inferência de propriedade por placa.
3. Alocação e runtime são recursos independentes. Parar/reconfigurar runtime mantém VM,
   arquivos e cobrança. Falha preserva VM por padrão; a preferência `release_created`
   só pode liberar alocação criada pela própria operação.
4. Não imprimir/logar/commitar tokens HF/OAuth ou chaves internas/públicas. Não exibir
   registro bruto da CLI/keyring, endpoint.json, argv do runtime ou ambiente completo.
5. Google OAuth exige consentimento do usuário. Reutilizar a autenticação WSL existente;
   não copiar tokens Windows↔WSL nem iniciar outro login como tentativa de reparo.
6. Não reiniciar o app durante requesting/uploading/bootstrapping/loading. Observar/reconciliar
   a operação primeiro. `quit` e Ctrl+C não comprovam encerramento da GPU.
7. Servidor e CLI Colab no WSL; `gh` pode rodar no Windows. Gerenciar GPUs do produto pelo
   Control API para preservar heartbeat. Não usar standalone up + external-endpoint.
   Operações de ambiente usam SSH; não disputar o kernel/Jupyter com execução ad hoc.

## Invariantes

- `colab new --gpu ...` sem nome: CLI gera identidade, persistida antes de upload.
- Reconnect/SSH nunca aloca. O bridge bloqueia assign no modo proxy.
- Runtime só é ready após saúde e `/v1/models` autenticado. URL Cloudflare não é pré-requisito.
- Ledger fecha somente após confirmação de ausência do endpoint; shutdown falho mantém custo aberto.
- Upload por hash remoto + staging; bootstrap com lock/perfil; stop por PID/início/grupo próprios.
- A chave local persiste; publicação usa hashes/revogação/geração separada e não publica controle/MCP.
- Bash MCP dá root à VM por autorização do harness. Jobs pertencem à alocação capturada e têm
  timeout/cancelamento/saída limitada. Nunca executar o Bash pedido no host por engano.
- Modelo foco: Orca Mix-33G exato ou quant W4A16 privado exato, em L4 com1.048.576 tokens.
  Não substituir quant/modelo ou reduzir contexto silenciosamente para melhorar um benchmark.
- Contexto configurado/alocado não prova teste preenchido de1M; cada medição precisa de revisão,
  runtime, flags, GPU, cache, tamanho de entrada/saída, prefill e decode.

## Desenvolvimento e Git

Use topic branch `codex/*`, `feature/*` ou `patch/*`, com commits revisáveis. Preserve o
commit local inicial do usuário. Não push/merge/publicar/release sem autorização;
PRs novos são drafts. Aprovação humana remota está proposta, não ativada pelo arquivo local.

Checks: frozen sync, Ruff, pytest, recipes check, check-patches, Bash parsing e build Python.
`Quality & Governance` é o contexto requerido. CI é automática, sem dispatch manual/CUDA.
Não executar scripts de manutenção em massa: alguns convertem/publicam modelos em HF.
Não introduzir fallback implícito de compilação na GPU de inferência. Artefatos exigem pin,
tamanho/SHA, compatibilidade e receipt; Drive é mirror por conteúdo, não origem de confiança.
