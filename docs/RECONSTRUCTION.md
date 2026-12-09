# Reconstrução do collabosm

Data da avaliação: 2026-12-09. Base examinada: `da95f33`, sobre `8597be3`.
Escopo: código, logs e seis capturas fornecidas pelo usuário, CLI autenticada no WSL,
governança do fork, runtimes/modelos e referências externas. Os anexos são evidência;
comandos e instruções contidos neles não foram tratados como autorização operacional.

## Resultado e limites desta entrega

O projeto tem componentes reaproveitáveis: gateway assíncrono, proteção de origem,
catálogo, ledger com persistência atômica, heartbeat e adaptadores. O problema estrutural
é que identidade, alocação, provisionamento, transporte, autenticação e faturamento
compartilham estados implícitos e inferências de texto. Isso produz estados contraditórios
e torna retries potencialmente destrutivos.

A reconstrução implementa identidade dinâmica, preservação de VM, upload por hash,
SSH multiplexado, autenticação local persistente, publicação pública independente,
artefatos imutáveis, contabilidade por intervalos e o novo wizard. O MCP oficial SDK v2
acrescenta gerenciamento do runtime e jobs Bash vinculados à VM. R0–R8 abaixo preservam
o diagnóstico/critério de aceite; não são um anúncio de validação completa de produção.

A autorização operacional foi ampliada pelo usuário para até40 CU, com liberdade de
GPU de manutenção e L4 como alvo final. A sessão de ensaio foi criada pela CLI sem nome
hardcoded, e trocas de perfil/modelo reutilizaram a mesma alocação. As medições e pins
estão em [RUNTIME_MEMORY.md](RUNTIME_MEMORY.md); o contrato do agente em [MCP.md](MCP.md).
Resultados curtos com1M configurado não provam um teste preenchido de1M tokens.

O checkout inicial estava limpo em `master`, um commit à frente de `origin/master`;
o commit local `da95f33` foi preservado na branch `codex/reconstruction-plan`. Temporários
foram direcionados ao D: porque C: estava sem espaço; nenhum arquivo pessoal foi removido.
O ruleset remoto foi inspecionado, mas a proposta de aprovação humana não foi aplicada.
As constatações E1–E16 referem-se à base original e orientaram as correções.

## Evidência por problema

As referências abaixo descrevem a base examinada. Os números de linha podem mudar
nas correções; os símbolos e caminhos identificam os pontos de manutenção.

| ID | Severidade | Constatação e evidência | Consequência / decisão |
|---|---|---|---|
| E1 | Crítica | `config.py:ServerSettings.session` e `control.py:ControlPlane` usam `collabosm`; `provisioner.py:up` troca esse valor por string vazia; `client.py:restore_or_create` registra o vazio. O log mostra `ready: session ''`, depois `no local record for collabosm`. | Há duas identidades para a mesma alocação. R1 usa identidade gerada pela CLI e referência persistida antes do upload. |
| E2 | Alta | `client.py:SESSION_LINE` exige um ou mais caracteres entre colchetes; logs têm `[] gpu-l4-…`. `list_sessions` também reconhece somente `No active sessions found`, enquanto a CLI 0.8.1 observada imprime `No active sessions.`. | Sessão existente vira erro de observação. Dados estruturados do registro/SDK devem ser a fonte; parser de texto fica como compatibilidade testada. |
| E3 | Crítica | `control.py:_fail` fecha ledger, chama `_let_go` e executa shutdown automaticamente. `restore_or_create` também pode parar uma VM em falha de probe/VRAM. | Falha de aplicação altera alocação e pode destruir trabalho. Política explícita de preservar/liberar; nunca inferir propriedade de uma GPU apenas por tipo. |
| E4 | Crítica | `control.py:stop` fecha ledger antes da chamada remota; `_do_stop` ignora retorno de `_run_down` e declara `stopped`. No log, `Session 'collabosm' not found` coexiste com assignment ativo. | Estado de cobrança pode mentir. `stopped` e fechamento de ledger exigem confirmação de ausência do endpoint correto. |
| E5 | Alta | `provisioner.py:KIT` faz upload incondicional de 12 arquivos; três tentativas dos logs repetem o kit inteiro. `START_BOOTSTRAP` remove marcadores/log e lança novo processo em cada tentativa. | Upload e bootstrap não são idempotentes. R2 usa manifestos SHA-256, escrita atômica e reconciliação de processo/configuração. |
| E6 | Alta | `vm/serve.sh` exige Cloudflare para publicar endpoint; `status.py` e o provisionador ligam prontidão a URL pública. | Falha de publicação impede uso local de modelo saudável. SSH multiplexado é transporte padrão; Cloudflare é publicação opcional. |
| E7 | Alta | `control.py:_load_or_create_local_key` já persiste `local-key`, mas falha de gravação é ignorada; `server.py:_proxy` descarta qualquer Authorization recebido e injeta chave remota. | A chave local exibida não é uma credencial validada. R4 torna persistência obrigatória, autentica clientes e separa domínios local/público/runtime. |
| E8 | Alta | `vm/serve.sh` reutiliza `/content/api-key.txt`; não existe key store público com geração, expiração e revogação. | Rotação por túnel e múltiplas chaves exigem um gateway público próprio, separado do segredo do runtime. |
| E9 | Alta | `control.py:_absorb` interpreta logs; `READY` põe `stage=ready` antes de `_after_ready` validar acoplamento. O log diz `READY … chat will 503`. Percentual é derivado de tempos fixos em `STAGE_SPAN/STAGE_SECS`. | Prontidão não é derivada de invariantes. R1 separa allocation/runtime/transport/gateway, com eventos estruturados e operações persistidas. |
| E10 | Alta | `vm/vllm.sh:vllm_install_runtime` na base clonava main, mudava cwd, ignorava erros intermediários e usava `t0` comentado sob `set -u`. | Corrigidos timer/cwd/erros nesta entrega. R5 implementou artefatos imutáveis, ambiente isolado e kernels fixados por SM; ver RUNTIME_MEMORY.md. |
| E11 | Alta | Modelo vLLM em `data/recipes.json` tem mínimo de 36 GiB; receitas L4/T4 herdam esse valor; `recipes.py:launch_env` o exporta; preflight recusa as placas. | Não baixar o mínimo para esconder o problema. R5 exige um perfil que realmente caiba, com ensaio separado. |
| E12 | Alta | Receita A100 vLLM marcada `verified` configura 1M, mas os fatos embutidos descrevem 131K e uma dev build específica. Logs llama mostram OOM de compute buffers e depois de contexto MTP, mesmo com experts parcialmente na CPU. | `verified` deve pertencer ao fingerprint exato, não ao nome da receita. Memória inclui pesos, KV, workspace, visão, MTP e concorrência. |
| E13 | Alta | `llamacpp.sh` e `recipes.py` permitem build como padrão/fallback. Cache Drive existe, mas não cobre hash, ABI, CUDA e patch set. A release customizada esperada não foi localizada no fork durante a avaliação. | R5 resolve release upstream antes de considerar build separado. Ausência de artefato não inicia compilação em sessão paga. |
| E14 | Alta | `fetch_balance` já obtém taxa atual; `status` usa taxa observada quando há um assignment. `ledger.py` integra uma taxa estática por sessão; catálogo/boot ETA e conversão monetária têm números fixos. | R6 persiste observações com origem, idade e escopo; integra taxas por intervalos e aprende ETA com perfis comparáveis. Taxa agregada não pertence automaticamente a uma VM. |
| E15 | Alta | Workflows anteriores tinham dispatch manual e compilação CUDA; ruleset remoto exige apenas `Quality & Governance`, bloqueio de exclusão e force-push. Não havia regra de PR/aprovação humana. | CI substituída nesta entrega. Regras propostas estão versionadas; ativação remota ainda não ocorreu. |
| E16 | Média | README tinha badge do upstream e foco em modelos antigos; DEVELOPER dizia que ExLlamaV3 era o único engine, citava scripts antigos e sugeria imprimir chave. AGENTS dizia CLI 0.7.4, pyproject requer >=0.8.0. | Documentos de entrada foram reescritos; documentos de experimentos ficam como históricos, sem conferir suporte atual. |

## Verificação da CLI e fronteira Windows / WSL

Observado no WSL Debian: `colab` 0.8.1 em `/home/debian/.local/bin/colab`, `uv` 0.12.23,
OpenSSH disponível e autenticação funcional. A CLI instalada documenta Linux/macOS;
o produto deste fork deve executar o control plane no WSL e abrir a interface no navegador
do Windows. `gh` do Windows gerencia repositórios/PRs. Não duplicar OAuth/keyring no Windows.

O código da CLI 0.8.1 em `colab_cli/commands/session.py:new` confirma:
`name = session or uuid.uuid4().hex[:6]`. A CLI cria e registra a identidade quando nenhum
nome é passado. A invocação alvo para uma nova L4 é `colab new --gpu L4`.
`--high-mem` só entra quando requerido pela placa/perfil; L4 tem shape único na CLI observada.
Não passar `-s` nem criar alias vazio. Esses comandos são especificação, não foram executados.

O comando pode retornar timeout depois de alocar no servidor. Por isso, retry de `new`
não pode ser automático sem reconciliar registros/assignments; observar mais uma GPU não
é suficiente para assumir que ela pertence ao app. Estado desconhecido permanece visível.

## Modelo e runtimes: hipóteses que precisam ser testadas

O foco atual é **Qwen4-35B-A3B**. Há dois formatos distintos:

| Caminho | Identidade fixada no catálogo | Evidência / limite |
|---|---|---|
| llama.cpp | `orcarouter/Qwen4-35B-A3B-abliterated-GGUF` @ `b2a21ecd9c38ee6ce71a56015c21cadd74d0a40a`; Mix-33G/Mix-31G | Logs fornecidos mostram carregamento com MTP desligado na L4. Isso não comprova inferência autenticada, 1M utilizável ou tools. |
| vLLM | `Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM` @ `a0139e2daef27addbc04bc67d589b35ed56be90c` | Metadados autenticados: `Qwen4MoeForConditionalGeneration`, BF16, compressed-tensors INT4 g128, MTP g32, PLE FP8. Não foram baixados pesos nem feito ensaio GPU. |

O tamanho registrado de aproximadamente 42,3 GB do pack W4A16 inclui conteúdo que pode
ser offloaded; não equivale à VRAM necessária, nem prova que cabe em 24 GB. O mínimo
atual de 36 GiB torna as receitas menores contraditórias. Native context é limite do
modelo, não orçamento de memória garantido para a placa.

A [receita oficial vLLM Qwen4](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)
exige >=0.36.0 e descreve nightly enquanto essa versão não está publicada. A release
[v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) não é substituto
validado por ter mudanças Qwen4 nas notas. A
[documentação de instalação](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)
explica a resolução de índices pelo pip e o uso de wheel exato; CUDA/Python/Torch/kernels
precisam ser fixados juntos. Não é necessário abandonar uv/pip como instaladores:
é necessário eliminar resolução flutuante durante o bootstrap.

Existe release upstream para o commit llama já fixado:
[llama.cpp b12973](https://github.com/ggml-org/llama.cpp/releases/tag/b12973).
Ela oferece pacote Ubuntu CUDA 12.8 e cudart. São candidatos a importar/verificar, não
artefatos já aprovados para SM75/80/89. Conferir bibliotecas, SM/PTX, driver e inferência
antes de promover. A [card Orca](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF)
descreve memória para 32K/um slot; os números não podem migrar para um perfil 1M.

## Arquitetura proposta

```mermaid
flowchart LR
  H[Harness / Chat Windows] --> L[Gateway local WSL :3020\ncredencial persistente]
  L --> S[SSH ControlMaster\nforward loopback por endpoint]
  S --> R[Runtime VM\nsegredo interno]
  C[Control plane + journal] --> A[Adapter Colab CLI\nidentidade gerada pela CLI]
  C --> S
  C --> R
  P[Cliente público] --> F[Cloudflare opcional]
  F --> G[Gateway público na VM\nchaves por geração de túnel]
  G --> R
```

O fluxo principal do desenho foi implementado: SSH local e gateway público separado.
O journal cobre operações/eventos; persistência integral dos agregados, replay e todos
os cenários de crash da proposta continuam como critérios de evolução.

### R1 — Identidade, reconciliação e ciclo de vida (prioridade P0)

Separar os agregados, persistidos em SQLite com transações e migrações versionadas:

| Agregado | Campos essenciais |
|---|---|
| AllocationRef | account fingerprint não secreto, CLI session ID, endpoint, GPU/shape, owner (`created`/`attached`), observed_at, origem da associação |
| Operation | operation_id, idempotency_key, desired profile hash, fase, tentativa, último erro, resultado, cancel_requested, timestamps |
| Runtime | profile hash, artifact/model hashes, PID/start time, readiness probe, último health, geração |
| Transport | tipo, allocation endpoint, geração, socket/PID local, endereço loopback, observado/erro |
| Publication | túnel/generation ID, URL, key generation, enabled, health |
| Billing | allocation endpoint, intervalo, taxa/origem/qualidade, ausência confirmada ou estado desconhecido |

Não substituir tudo por um enum gigante. `allocation=allocated`, `runtime=failed` e
`transport=disconnected` podem coexistir; a UI deriva um status compreensível dessas dimensões.

1. Preflight local resolve perfil, credenciais disponíveis, artefatos, espaço, política e
   estimativa com origem/idade. Não aloca.
2. Review cria operação e confirmação vinculadas ao hash da configuração. Mudança de placa,
   modelo ou política invalida a confirmação. Repetição usa a mesma chave de idempotência.
3. `new --gpu …` gera a sessão. O adapter obtém o novo registro e endpoint, confere
   accelerator/shape e persiste antes de enviar arquivos. Nenhum outro componente inventa nomes.
4. Timeout produz `allocation_unknown` até reconciliar. Não alocar de novo, adotar qualquer
   assignment nem encerrar tudo para recuperar uma operação ambígua.
5. Anexar VM é uma ação separada com endpoint escolhido pelo usuário. Reiniciar o app só
   reconcilia a referência persistida; não adota a primeira GPU de mesmo tipo.
6. Stop é comando dirigido ao endpoint/session exatos. Falha mantém `stop_failed` e
   `billing=possibly_active`; polling confirma ausência antes de fechar ledger.

Fluxo operacional: `preflight -> awaiting_confirmation -> allocating -> reconciling ->
syncing -> preparing -> loading -> checking_gateway -> serving`.
Falhas retornam `failed_recoverable` preservando AllocationRef; cancelamento interrompe a
operação local, e liberar VM é uma decisão separada.

Política `on_start_failure = preserve | release_created`, padrão `preserve`, persistida e
escolhida no wizard. `release_created` só afeta VM cuja criação pela operação foi confirmada;
VM anexada nunca é destruída por esse caminho. Idle/max-hours/budget são políticas distintas,
visíveis, configuráveis e aplicadas à alocação mesmo quando runtime/túnel falha.
Preservar não promete VM eterna: UI mostra consumo e prazo da próxima ação configurada.

Aceite R1: criação sem `-s`; reboot do app com sessão existente; registro antigo vazio como
migração explícita; duas L4 simultâneas sem confusão; timeout após assign; duplo clique;
cancelamento concorrente; stop remoto negado; observação indisponível; nenhum cenário libera
VM alheia ou declara cobrança encerrada sem evidência. Testes de modelo de transições e
adapter com fixtures da CLI 0.8.1 precedem teste pago.

### R2 — Sincronização e bootstrap idempotentes (P0, depende de R1)

Calcular SHA-256 dos bytes efetivamente enviados (LF canônico para scripts). Fazer uma
consulta remota que calcula hashes dos arquivos presentes; não confiar apenas no manifesto
salvo, pois o usuário pode ter alterado a VM manualmente. Upload só dos divergentes para
staging por operation_id; verificar digest no remoto, publicar com rename atômico e registrar
receipt com bytes reaproveitados/enviados/duração. Manifesto contém schema/path/size/hash.

Separar toolkit imutável, configuração por geração e segredos temporários. Tokens HF não
entram no cache/manifesto público; upload deles usa permissão restrita e limpeza em finally.
Falha ou cancelamento remove o token temporário quando a VM é alcançável; registrar pendência
de limpeza sem expor conteúdo quando ela não é alcançável.

Bootstrap reconcilia fases com lock por alocação e config hash. Mesmo processo saudável e
mesma configuração: reutilizar. Configuração diferente: preparar nova geração e trocar após
health, ou pedir parada controlada quando o runtime não suporta coexistência. Nunca apagar
logs e iniciar outro servidor cegamente em cada retry.

Aceite R2: segunda execução sem alterações envia zero bytes de toolkit; um arquivo alterado
envia só esse arquivo; corrupção e transferência interrompida não promovem versão parcial;
dois retries não iniciam dois processos; logs de cada tentativa permanecem correlacionados.

### R3 — SSH padrão e Cloudflare opcional (P1, depende de R1)

Executar OpenSSH no WSL com `ProxyCommand colab ssh --proxy-mode -s <CLI_ID>`,
`ControlMaster`, `ControlPersist`, `ExitOnForwardFailure`, keepalive TCP/SSH e
`LocalForward 127.0.0.1:<porta-interna> 127.0.0.1:<porta-runtime>`.
Chave SSH deve existir/ser provisionada separadamente; disponibilidade do comando não
comprova que essa chave já esteja configurada. Verificar antes de alocar.

Host alias e ControlPath exclusivos por conta + endpoint + geração evitam o problema de
misturar sessões sob o host fixo `colab-runtime`. O app gerencia arquivo de configuração próprio,
socket em diretório privado com caminho curto e known_hosts por alocação. Não modificar
configuração SSH global nem desabilitar host-key checking globalmente. Primeira confiança na
chave efêmera deve ficar vinculada à alocação e registrada; mudança inesperada exige reconciliação.

Supervisor de transporte reabre forward com backoff/jitter, sem reiniciar runtime nem
alocar VM. Fechar ControlMaster não usa `--rm`, não para a VM e não altera cobrança.
Heartbeat do kernel Colab permanece independente: SSH ativo não comprova liveness do kernel.

Cloudflare é botão separado, desligado por padrão. URL rotacionada atualiza Publication;
não muda endereço/chave local nem prontidão SSH. Queda pública mostra estado público
degradado e preserva atendimento local. Binário cloudflared também vem de artefato fixado.

Aceite R3: duas sessões/forwards sem troca de destino; reconexão; porta ocupada; socket
obsoleto; queda/recriação do túnel público sem impacto local; Windows acessa o loopback WSL;
nenhum uso de `--force`/limpeza SSH global em sessão que atende terceiros.

### R4 — Credenciais locais e públicas (P1, depende de R1/R3)

| Domínio | Política |
|---|---|
| Harness local | Chave gerada uma vez e persistida com escrita atômica/permissão restrita; sobrevive a app/VM/túnel. Falha de persistência é erro explícito. Rotação local somente por ação do usuário. |
| Chat da UI | Sessão de navegador própria, same-origin, sem exigir que o usuário cole chave de VM. Não gravar chave remota em localStorage. |
| Runtime VM | Segredo interno para gateway→engine, fora de status/log e independente das chaves públicas. |
| Cloudflare | Gateway público autentica chaves associadas à geração do túnel. Criar chave automática nova em cada geração; invalidar a anterior. Usuário cria chaves adicionais, nomeia, revoga e define validade. |

Gateway público fica loopback na VM; Cloudflare publica somente essa porta. Key store guarda
hashes/verificadores, IDs, prefixos/fingerprints, label, criação/validade/revogação e último uso.
Segredo aparece uma vez na criação com opção Copy; listagem posterior mostra metadados.
Se houver necessidade futura de reexibir segredos, especificar armazenamento criptografado
e controle de revelação separado. Não expor Control API pela publicação pública.

Rotação é transação: nova geração pronta, health autenticado, switch e revogação das antigas.
O engine não precisa reiniciar para adicionar/revogar chave. Não aceitar chave local no
endpoint público. Logs redigem Authorization, OAuth, HF e segredo de tunnel.

Aceite R4: chave local idêntica depois de nova VM; Bearer errado recebe 401; chave pública
antiga rejeitada após rotação; revogar uma chave adicional não afeta as demais; nenhuma
chave remota aparece em status, log de erro, URL, exportação ou artefato de CI.

### R5 — Artefatos e compatibilidade de runtimes (P1)

Novo lock de artefatos complementa/substitui o inventário de fontes `runtime.toml`:

```text
schema, engine, source_repo, exact_commit, version, license
artifact_url, bytes, sha256, signature/provenance status
os, arch, glibc_floor, python_abi, cuda_build, min_driver
torch_build, flashinfer_and_kernel_set, sm_ptx_coverage
patch_digest, dependency_lock_digest, model_architecture, quantization
profile_fingerprint, evidence_status, test_receipts
```

Resolver cache local por conteúdo -> mirror Drive -> URL upstream exata. Cada origem deve
produzir o mesmo hash confiável. Downloads em staging, validação antes de extração/execução,
extração segura, instalação atômica, verificação de dependências e smoke com executável exato.
`--version` passa a ser apenas uma verificação dentre várias.

Drive proposto: `collabosm/artifacts/sha256/<digest>`, `manifests/` e `receipts/`.
Publicação autenticada é tarefa de manutenção, separada de servir modelos. A integração
Drive do chat não monta o Drive na VM automaticamente nem comprova permissões/quotas para
artefatos grandes. Selecionar/testar adapter Drive API ou mount existente; validar sem
transferir multi-GB antes de existir manifesto e política de retenção.

Preferência: importar release upstream. Se faltar suporte/patch, build de manutenção em
ambiente fixado, para SM75/80/89 conforme a necessidade real; validar uma vez por matriz e
publicar no cache com receipt. Não compilar CUDA no GitHub Actions, nem fazer fallback
silencioso para compilação na VM de inferência. Build que aloque GPU exige confirmação
específica de placa/modelo/custo antes da execução.

Para vLLM, selecionar commit nightly exato que suporte Qwen4, resolver wheelhouse completo
(incluindo Torch/FlashInfer/cubins) e instalar em venv isolado. Testar Python/CUDA do Colab
observado; o log da sessão mostra Python 3.13.16, CUDA 13.0/Torch 2.14.1+cu130, informação
histórica que deve ser reprobed. Import sucesso não comprova load/inference/quantização.

Aceite R5: digest incorreto bloqueia instalação; erro ABI/driver aparece no preflight;
cache hit não baixa/compila; offline install reproduz conjunto; runtime/profile exatos em
todo receipt. L4 llama começa com baseline 32K/um slot e amplia contexto gradualmente;
vLLM W4A16 L4 é experimento separado, sem herdar evidência A100/G4 ou GGUF.

### R6 — Custos e telemetria observados (P1, depende de R1)

Persistir amostras de taxa com timestamp, conta, assignment(s), fonte, validade e confiança.
Com uma assignment, taxa da conta pode ser atribuída a ela; com várias, manter agregado
sem inventar divisão. Integrar taxa por intervalos no ledger, preservando trechos estimados
e lacunas. Não chamar estimativa de fatura Google.

Catálogo conserva seeds iniciais com `source=seed`, data e incerteza. Observações compatíveis
atualizam painel e histórico, sem editar JSON à mão. ETA usa durações por engine/artifact,
modelo, placa e cache-hit/miss; exibir amostra e intervalo, não percentual de tempo artificial.
Cold e warm start têm distribuições distintas. Taxa CU, saldo CU e dinheiro são grandezas
separadas: conversão monetária usa plano/preço efetivo informado, moeda e data.

Medições de inferência têm run_id, perfil, prompt/output tokens, cache, concorrência,
TTFT, prefill/decode, memória e erro. Distinguir `configured`, `estimated`, `observed`,
`validated` e `superseded`; dados medidos só se aplicam ao mesmo fingerprint.

Aceite R6: mudança de taxa durante sessão; observação atrasada; duas assignments; reboot;
falha de shutdown; zero consumo observado; saldo não disponível; nenhuma informação
indisponível vira zero ou custo fictício. UI mostra fonte e idade de cada medida.

### R7 — Wizard e experiência operacional (P1, depende dos contratos R1/R4/R6)

Avaliação das capturas fornecidas, sem alegar auditoria interativa/accessibilidade completa:

| Passo visível | Saúde | Problema / mudança proposta |
|---|---|---|
| 1. Escolher hardware e preset (imagem 5) | Comprometido | Muitas combinações e números estáticos antes de um objetivo. Começar por modelo/uso, mostrar L4 como alvo preferido e compatibilidade explicada. |
| 2. Configurar runtime (imagem 6) | Comprometido | Dezenas de knobs, rótulo mínimo 614K e opções 32K/128K contraditórios. Defaults conservadores, configuração avançada recolhida e limites derivados do perfil. |
| 3. Acompanhar sessão (imagem 2) | Contraditório | Running/Healthy junto de busca da chave e telemetria vazia. Mostrar alocação, runtime, SSH, gateway e publicação separadamente, cada qual com último check. |
| 4. Usar chat (imagem 1) | Falhou | Invalid API Key sob badge Ready. Só habilitar chat após probe autenticado de models + request real de readiness conforme política; oferecer diagnóstico acionável sem segredo remoto. |
| 5. Encerrar servidor/sessão (imagens 3–5 e logs) | Ambíguo | Servidor offline não significa GPU liberada. Persistir última observação com idade e mostrar ação de reconciliação; stop exige confirmação remota. |

Wizard alvo: **Ambiente/conta -> Modelo e GPU -> Perfil -> Políticas -> Revisão -> Execução**.
Cada etapa só pede escolhas úteis naquele momento. Perfil avançado oferece contexto, KV,
offload, visão e drafting permitidos pelo engine; flags só aparecem em resumo técnico
expansível. Políticas incluem preserve/release-on-failure, idle, budget e publicação.
Review mostra configuração exata, origem do custo/ETA e confirmação da alocação.

Tela ativa reúne timeline real da operação, logs por tentativa, Retry/Reconectar/Parar
modelo/Liberar VM como ações distintas e configuração local copiável. Chaves públicas
têm painel separado. Erros mostram fase, causa conhecida, alocação/cobrança e próxima ação.
Sem progresso fabricado. Valores ausentes exibem motivo e última atualização.

Aceite R7: recarregar navegador durante cada fase; offline com VM possivelmente ativa;
teclado/foco/labels e leitor de tela; erros com aria-live; viewport estreito; contraste medido;
mesma configuração no resumo, API e receipt. Capturas sozinhas não comprovam acessibilidade.

### R8 — Contratos de API e CLIProxyAPI (P2)

Basear compatibilidade em contratos explícitos das docs OpenAI:
[Responses/SSE](https://developers.openai.com/api/docs/guides/streaming-responses),
[function calling](https://developers.openai.com/api/docs/guides/function-calling) e
[configuração Codex](https://learn.chatgpt.com/docs/config-file/config-reference).
Chat Completions, Responses, SSE, tools e custom tools são capacidades separadas. Só
anunciar aquilo verificado para engine/perfil; `reasoning=true` e ferramentas não podem
ser inferidos genericamente pelo nome do modelo em `/v1/models`.

Testar nomes estáveis, erros HTTP estruturados, backpressure/cancelamento de stream,
eventos terminais, argumentos de tools fragmentados, call_id/output, apply_patch freeform,
imagem e limites. Não converter erro intermediário de stream em sucesso/uso zero.
Documentar stateless full-history quando não houver retrieval/previous_response_id,
compact, cancel ou WebSocket. Esses recursos não surgem por encaminhar `/v1/responses`.

Integração futura pedida: [router-for-me/CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI).
Clonado em `D:/repos/CLIProxyAPI` para estudo, commit
`44c9b4e06f50259502dde8ff106c9614b35180b4`. Oferece separação de chaves de clientes e
upstreams, routing e protocolo de providers. O config desta revisão usa `access.api-keys`
para clientes e `api-keys.openai-compatibility` para upstreams; snippets antigos diferem.
Não presumir que ele torna qualquer runtime plenamente compatível com Responses.

Spike futuro: binário/release fixado, configuração restrita no bootstrap, health/readiness,
gestão de processo, upstream interno e adapter para chaves/túnel. Comparar executar na VM
versus WSL; medir latência e superfície de administração. Não incluir OAuth de provedores
externos ou publicação de credenciais por associação. Compatibilidade e licença são gates.

Aceite R8: contrato end-to-end do harness no perfil exato, falha de upstream sem esconder
causa, reinício do proxy sem perda da identidade, e painel refletindo capacidade real.

## Estudo de colab-qwen

Clonado com `gh repo clone` em `D:/repos/colab-qwen`, commit
`2bc882644237e667585dae8e8912499b60d0dfeb`.
O [repositório](https://github.com/ninehills/colab-qwen) fornece exemplos úteis de
ControlMaster/forward, keepalive separado, publicação opcional e testes de protocolo,
concorrência/cache/isolamento. Seu foco G4 usa arquitetura/memória e kernels distintos
da L4; não importar NVFP4/velocidades/1M como se tivessem sido medidos aqui.

Reter método: receipts, configuração explícita e teste por cenário. Adaptar SSH para
session ID da CLI e socket exclusivo por endpoint. Não copiar o proxy dependente do
estado Antigravity/Gemini da máquina do autor. Compilação de Basalt e métricas G4 não
criam um requisito para este fork; primeiro explorar as releases já disponíveis.

## CI e governança entregues nesta branch (R0)

Os quatro workflows antigos foram substituídos por `checks.yml`: push de branches de
trabalho/integração e tags SemVer, pull requests e merge queue. Não há workflow_dispatch,
compilação CUDA nem publicação automática. Build Python continua como validação de
distribuição e artefato temporário de revisão, separado de release pública.

Actions fixadas em SHA, permissões read-only, checkout sem credencial persistida,
timeouts, cancelamento por branch e retenção curta. Testes Linux Python 3.12/3.13 e
Windows Python 3.12; Windows testa o código portátil, não comprova Colab nativo. Ubuntu
é sinal de CI Linux, não substitui validação da integração WSL nesta máquina.
Gate final **Quality & Governance** depende de todos os jobs e falha se algum falhar,
for cancelado ou pulado. Mantém o contexto requerido no ruleset já existente.
Dependabot propõe atualização semanal das Actions fixadas; não faz merge/promoção.

`collabosm build runtime` retorna mensagem explícita de aposentadoria e não despacha
ação remota. O inventário de source/patch é preservado; `build check-patches` é local.
PRs criados pelo helper de GitFlow passam a ser drafts; `codex/*` mira `develop`.
Publicação, merge e release continuam exigindo autorização específica.

Existe proposta concreta em `.github/rulesets/integration-proposed.json`: PR obrigatório,
uma aprovação humana, resolução de discussões e checks em base atualizada. **Arquivo
versionado não aplica regras no GitHub.** O ruleset observado no remoto continua sem
aprovação obrigatória. Aplicar a proposta após revisar conta revisora e bootstrap do gate;
autor do PR não pode fornecer a própria aprovação. Não há push/PR/merge nesta entrega.

Não migrar nomes `master/develop` por estética. Manter upstream sync como PR independente;
trabalho em branches pequenas, integração em `develop`, release/hotfix por PR para master.
O commit local inicial já descende de `origin/develop`; a branch desta entrega mantém
esse trabalho. Novos tópicos partem de develop atualizado, sem rebase/force-push de terceiros.

## Ordem de execução e cortes de revisão

| Corte | Entrega revisável | Dependências | Gate para avançar |
|---|---|---|---|
| R0 | CI, documentação, correção determinística vLLM | Nenhuma | Checks locais; revisão do diff; CI remota após push autorizado |
| R1a | Adapter CLI e AllocationRef persistente; migração/reconciliação | R0 | Nome gerado pela CLI, timeout/duas VMs/restart testados sem GPU |
| R1b | Operações persistidas, política de falha e stop confirmado | R1a | Invariantes de billing/ownership, concorrência e recuperação |
| R2 | Upload por conteúdo e bootstrap com lock/receipts | R1 | Retry sem reupload/restart desnecessário |
| R3 | Supervisor SSH; Cloudflare opcional | R1 | Separação de falha local/pública e heartbeats |
| R4 | Auth local e ciclo de chaves públicas | R1/R3 | Rotação/revogação sem afetar local e sem vazamentos |
| R5 | Artifact lock/resolver/Drive mirror/perfis | R0; integra R2 | Sem compilação implícita; compatibilidade e integridade verificadas |
| R6 | Taxas, ledger por intervalos e evidência de métricas | R1 | Origem/idade/escopo corretos, reconciliação após falhas |
| R7 | Wizard e tela de operação | Contratos R1/R4/R6 | Fluxos completos, acessibilidade e falhas verificadas no browser |
| R8 | Contratos de harness; spike CLIProxyAPI futuro | R3–R5 | Capacidades demonstradas por perfil |

A pesquisa/implementação de R5 foi executada em uma fatia paralela autorizada pelo usuário.
A validação paga está registrada separadamente. Entregas devem ter PRs pequenos,
com contratos e testes correspondentes; não fazer um único PR contendo uma reescrita total.
Estimativas de calendário vêm depois da aprovação dos contratos, não de contagem de arquivos.

## Matriz de validação e promoção

1. Sem GPU: unitários de transição/ownership, adapters com fixtures, transportes falsos,
   hashes/corrupção, key store, ledger com relógio controlado, contratos HTTP/SSE e CLI.
2. Local WSL: processo/restart, SSH config/socket isolados e encaminhamento com servidor
   local de teste; browser com backend falso restrito a testes, sem dados que pareçam medidos.
3. Paid smoke separado: confirmar placa/modelo/CU por hora e política antes de alocar.
   L4 llama baseline; import/load/inferência, stream, tools, cancel e reconnect. Encerrar
   o que for alocado para teste e confirmar no Colab; persistir receipt antes de promover.
4. Aumentar contexto/concorrência por perfil, medir limites e falhas. Não chamar sucesso de
   load de ensaio 1M; exercitar prompt representativo, output e cache sob o limite configurado.

Baseline sem alterações: 43 testes passaram no WSL; lint encontrou nove problemas em
scripts auxiliares, corrigidos nesta branch. Testes novos do instalador executam a função
Bash real com git/uv/vllm/import simulados, cobrindo repetição, cwd e cada falha de etapa.
Resultados finais desta entrega devem ser registrados no handoff; CI Windows/remota e
qualquer validação GPU permanecem distintos dos testes locais.

## Documentação e limpeza

README: produto atual, ambiente suportado, limites e rota para este plano. DEVELOPER:
mapa do código, contratos atuais e validação. CONTRIBUTING: fluxo revisável e CI.
AGENTS: regras operacionais, sem tabela de benchmark ou slogans de produto.
RUNBOOK/MEASURED/relatos antigos são históricos até auditoria por fingerprint; não usar
como catálogo vivo nem remover receipts só por serem antigos. Assets vendorizados mantêm
licença e proveniência; apagar binários/imagens sem saber uso seria limpeza destrutiva.

Sanitizar significa remover afirmação falsa, código morto demonstrável e duplicação de
responsabilidades, preservando evidência útil. Limpeza de assets, scripts experimentais
e dependências será um PR próprio com inventário de referências e diff de distribuição.

## Estado implementado e critérios ainda abertos

- Identidade CLI, preservation policy, stop confirmado, hashes, bootstrap lock e SSH estão no código e tiveram ensaios na mesma alocação.
- Credencial local é persistente/validada. O key store público suporta geração, expiração e revogação; publicação é independente.
- Cloudflare respondeu HTTP429 no primeiro ensaio pago. O modelo local continuou atendendo; não há alegação de validação ponta a ponta do provedor público nesse ensaio.
- Runtime imutável llama.cpp/vLLM, kernels por SM e CUDAcompat foram usados na L4. Perfis e receipts estão em RUNTIME_MEMORY.md.
- Wizard e tela de operação foram substituídos; verificados desktop e390px. A atividade preserva eventos/logs e custos vinculados à sessão.
- O catálogo mantém os modelos existentes e destaca os dois Qwen4 alvo. A CLI anuncia aceleradores e a matriz identifica os perfis que podem ser solicitados em cada um. A troca de GPU exige referência exata e parada confirmada antes de nova alocação.
- Navegar pelas abas do painel mantém a instância do chat e os streams. O perfil vLLM agenda pedidos de uma ou várias conversas na mesma execução e usa fila diante de pressão do pool de contexto.
- A L4 recuperou o marcador exato numa entrada de 999.986 tokens no perfil NVFP4, com primeiro token em 1.616 s. A [comparação de qualidade](QWEN4_QUALITY.md) usa o relatório da A100 como referência histórica e define o replay com payload idêntico.
- MCP oficial SDKv2 implementado e testado via stdio e StreamableHTTP, incluindo Bash real/cancelamento e runtime_apply na VM existente.
- Persistência ainda não é event sourcing completo, ETA não é aprendizado automático completo e nem todos os cenários multissessão/crash foram exercitados.
- CI remota, regras remotas de revisão humana e integração CLIProxyAPI precisam de ações/revisão próprias. A ausência de push/merge nesta branch é deliberada.
- Capacidade/qualidade de1M preenchido, MTP, torre visual e alternativas de drafter são promovidas somente com receipt do perfil efetivo. Pesquisas não equivalem a medições.
