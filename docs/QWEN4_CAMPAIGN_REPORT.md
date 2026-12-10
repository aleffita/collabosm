# collabosm e Qwen4 Orca na L4

Relatório da reconstrução e da campanha de otimização · 10 de dezembro de 2026

Base auditada em `main` no commit `2343f93`, após a integração da PR #36.

## Resumo executivo

**O Basalt-Ada gerenciado é o perfil mais completo validado na L4 para o Qwen4 Orca.** Recuperou um marcador em **1.048.514 tokens de entrada**, com o Engram residente em RAM, torre visual, DFlash2 e quatro vagas em um pool KV compartilhado. Na carga de agentes de 1M, duas rodadas sem cache em disco mediram **69,4–86,5 tok/s de decode solo** nos trechos após a leitura longa. O perfil de 820K fica como padrão do catálogo e o wizard oferece 1M na mesma VM. [Ensaio de 1M](evidence/qwen4-l4-basalt-managed-1m-2026-12-10.json) · [Repetição](evidence/qwen4-l4-basalt-conversation-cache-2026-12-10.json).

**O custo de voltar a um histórico longo depende de onde o KV ficou.** A mesma entrada de 1M teve TTFT de **464,67 s a frio**, **3,94 s com KV em VRAM**, **6,83 s retomando da RAM** e **37,79 s retomando do SSD** após recarregar o runtime. O ajuste de prefill já deixou pedidos curtos passarem durante uma leitura longa. Durante uma restauração do SSD, dois pedidos curtos ainda esperaram **32,62 s e 25,62 s**. A correção assíncrona tem testes em CPU e aguarda confirmação na L4. [Retomada](evidence/qwen4-l4-basalt-conversation-cache-2026-12-10.json) · [Contenção de I/O](evidence/qwen4-l4-basalt-restore-io-2026-12-10.json) · [Reserva de RAM](evidence/qwen4-basalt-async-restore-ram-reservation-2026-12-10.json).

**O vLLM segue como alternativa para rajadas maiores.** O Orca W4A16 com HiSparse completou **32/32 pedidos**, a **96,24 tok/s agregados**, e recuperou o marcador em **1.048.550 tokens**. Esse perfil de janela cheia usou texto com MTP e visão desligados. O llama.cpp com BasinKV chegou a **62,2 tok/s de decode solo** com MTP, visão e Engram em RAM, e recuperou **779.990 tokens** no perfil de um slot. [vLLM HiSparse](evidence/qwen4-l4-1m-hisparse-2026-12-09.json) · [BasinKV](evidence/qwen4-l4-basinkv-2026-12-10.json).

O Control Plane já permite trocar runtime, modelo e parâmetros em uma VM existente. Na conferência deste relatório, o Colab informou **0 alocações, 0 CU/h e 674,13 CU de saldo**. A queda desde a âncora de 724 CU foi **49,87 CU**, com **0,13 CU disponíveis no teto autorizado de 50 CU**. [Arquitetura](RECONSTRUCTION.md) · [Recibo de liberação](evidence/qwen4-l4-basalt-async-restore-2026-12-10.json).

## O que mudou no produto

| Área | Entrega |
| --- | --- |
| Sessão Colab | O WSL usa a CLI autenticada e chama `colab new --gpu …` sem nome fixo. A identidade gerada pela CLI é persistida antes do upload. A aplicação preserva os retries da CLI e reconcilia o endpoint exato na reconexão e na liberação. |
| VM e runtime | Parar ou reaplicar runtime preserva VM, downloads e cobrança. Falha preserva a VM por padrão. A preferência de liberação em falha só alcança a VM criada pela operação. Para trocar de GPU, o fluxo libera a atual e só solicita a próxima após confirmação. |
| Upload e bootstrap | Comparação por SHA-256 remoto, staging e publicação atômica. O bootstrap usa lock e identidade de configuração. Downloads e artefatos verificados podem ser reaproveitados quando muda o modelo ou os parâmetros. |
| Wizard e sessão ativa | O fluxo segue modelo → hardware → memória → políticas → revisão. A sessão ativa oferece reconfiguração, reconexão e ações distintas para parar runtime e devolver a GPU. O catálogo oferece as variantes compatíveis e o Colab confirma a disponibilidade. |
| Gateway e chaves | SSH multiplexado por alocação como transporte local. URL loopback e chave local persistentes. Cloudflare opcional, com geração de chaves por túnel, emissão adicional e revogação. As rotas de operação e o MCP permanecem locais. |
| Conversa e streaming | A conversa continua montada ao alternar as abas do produto. Heartbeats SSE mantêm a conexão durante prefill longo. O runtime só fica pronto após saúde e resposta autenticada do catálogo. |
| Consumo | Taxas observadas por intervalo alimentam o ledger. A interface identifica estimativas iniciais e observações. O ledger fecha após o Colab confirmar a ausência do endpoint. |
| MCP | Transporte stdio ou Streamable HTTP local. Ferramentas de status, seleção, reaplicação, parada e liberação. Jobs Bash ficam vinculados à alocação e têm cancelamento, timeout e saída limitada. |

[Operação e interface](../README.md) · [Arquitetura e estados](RECONSTRUCTION.md) · [API de desenvolvimento](DEVELOPER.md) · [Contrato MCP](MCP.md).

## Compatibilidade com o DeepSeek Harness

- **Descoberta.** `/models` e `/v1/models` expõem o alias `Qwen4`, a janela efetiva, visão quando a torre está ativa e `Off`, `Low`, `High` e `Xhigh` nos perfis compatíveis. O alias é aceito em Chat Completions e Responses. A versão Desktop 0.2.2-rc.5 usa `@deepseek-ai/dsh-llm-pi-ai` e tem um exemplo de configuração para o registro explícito das capacidades. [Configuração e campos](DEVELOPER.md#qwen4-no-deepseek-harness) · [Recibo de capacidades](evidence/qwen4-l4-multimodal-capabilities-2026-12-10.json).
- **Imagens e compactação.** A configuração antiga limitava a requisição inteira a uma imagem, inclusive as reenviadas. O vLLM passou a usar o limite de contagem nativo da versão fixada. A memória, o contexto e os limites do cliente governam o volume efetivo. Passaram testes com duas imagens no mesmo turno e oito no histórico mais uma nova. Uma sessão ACP isolada exercitou duas compactações reais, recuperou o marcador anterior e interpretou a nova imagem. O Harness guarda o histórico original e decide o que reenviar. [Imagens em conversas longas](QWEN4_EVALUATION.md#imagens-em-conversas-longas) · [Recibo de compactação](evidence/qwen4-l4-multimodal-capabilities-2026-12-10.json).
- **Ferramentas e delegação.** O preset Standard expõe criação e controle de subagentes. O teste do usuário confirmou criação no Standard. A trajetória anterior mostrava o quadro Team, no qual o primeiro `claim` já tinha reservado a tarefa para o lead. O segundo `claim` encontrou a tarefa em andamento. O erro posterior `SetNamedSecurityInfoW` com Win32 5 veio da preparação da sandbox Windows no workspace `Z:` e ocorreu antes da execução do PowerShell. A alternância de abas, o steering e a delegação operam em camadas diferentes. A evidência de criação de subagente não valida permissões em todos os workspaces. [Trajetória do quadro e preset](QWEN4_EVALUATION.md#delegação-no-deepseek-harness).

## O que cada runtime demonstrou na L4

| Perfil | Entrada efetiva recuperada | Decode solo observado | Concorrência e recursos |
| --- | ---: | ---: | --- |
| **Basalt-Ada `06fd7ec`**, Orca Mix-33G, K8V5 | **1.048.514** | **69,4–86,5 tok/s** em duas rajadas após o contexto cheio. **95,07 tok/s** no retorno a C1 em uma rodada com SSD. | Engram em RAM, visão dinâmica, DFlash2, pool elástico. 12/12 pedidos em 1 → 4 → 1. |
| **Basalt-Ada gerenciado 820K**, mesmo pack | **779.990** na qualificação | **92,97 e 93,64 tok/s** nos trechos C1 pelo gateway. | Engram em RAM, visão e DFlash2. 46,87 tok/s agregados em C4, TTFT p95 de 10,31 s. |
| **vLLM HiSparse**, Orca W4A16 | **1.048.550** | **43,99 tok/s**, mediana de três streams curtos. | Engram FP8 pinado na RAM. 1 → 32 → 1, 96,24 tok/s agregados em C32. O teste longo usou texto com MTP e visão desligados. |
| **vLLM NVFP4**, W4A16 com MTP e visão | **779.990** no controle de prefill 2.048 | **32,8 tok/s** em C1 na carga publicada. | 1.048.576 configurados e 1.134.952 tokens de KV reportados. 17,0 tok/s agregados em C4 e 25,37 s de TTFT p95. |
| **llama.cpp + BasinKV v13**, Orca Mix-33G | **779.990** | **62,2 tok/s** com um slot. **47,15–48,01 tok/s** sozinho no perfil de dois slots. | Engram IQ4_NL em RAM, visão BF16 em CPU, MTP nativo. O segundo perfil concluiu 1 → 2 → 1, com 8/8 pedidos. A prova acima de 720K é do perfil de um slot. |
| **llama.cpp b13099**, Orca Mix-33G | 1.048.576 configurados | **12,29 tok/s** em smoke curto. | Útil como referência do ponto de partida. Preenchimento de 1M e residência integral do Engram pendentes nesse perfil. |

Os números de decode acima vêm dos protocolos indicados. Um stream curto isolado, um trecho de rajada C1 e a taxa agregada de C32 medem cargas distintas. O pool inicial do Basalt 1M foi de cerca de **1,55 milhão de células**. As quatro vagas dividem o pool. Quatro históricos simultâneos de 1M exigiriam cerca de **4,19 milhões** de células. `975.744` foi uma capacidade de pool de uma tentativa HiSparse com MTP, medida distinta dos prompts efetivamente preenchidos. [Comparação dos runtimes](QWEN4_EVALUATION.md#comparação-de-runtimes-na-l4) · [Limites multimodais do HiSparse](evidence/qwen4-l4-multimodal-capabilities-2026-12-10.json) · [Configuração e residência](evidence/qwen4-l4-basalt-managed-1m-2026-12-10.json).

## Onde o TTFT caiu e onde ainda há fila

![TTFT por origem do KV e efeito do I/O em dois pedidos curtos](images/qwen4-l4-cache-ttft.png)

A primeira metade da figura usa a mesma entrada de **1.048.514 tokens** em quatro condições. A retomada do SSD preservou **1.048.513 tokens de KV** e o marcador após recarregar o runtime. O log atribuiu **30,80 s** à leitura de **11,28 GB** e **2,45 s** à restauração no dispositivo. A segunda metade usa um ensaio separado de sobreposição, no qual a conversa longa emitiu o primeiro texto em **38,68 s**. Os pedidos curtos saíram depois dela. Quando repetidos sozinhos, ambos reaproveitaram 31 dos 36 tokens. [Recibo dos quatro caminhos](evidence/qwen4-l4-basalt-conversation-cache-2026-12-10.json) · [Recibo dos pedidos sobrepostos](evidence/qwen4-l4-basalt-restore-io-2026-12-10.json).

| Intervenção | Resultado observado | Decisão |
| --- | --- | --- |
| Engram residente, commit imediato de GDN e K8V5 no Basalt | A região do Engram manteve 11.249.664 KiB de RSS e zero swap no ensaio longo. A medição de entrada fria de 779.990 tokens caiu de 364,55 s em K8V4 para 325,71 s em K8V5. | Usar K8V5 com DFlash2 como referência do Basalt. |
| Admissão de curtos durante prefill solo | O mesmo pedido curto durante o prefill de 779.990 tokens caiu de **263,16 s para 6,11 s**. Na janela de 1M, o canário curto chegou em **7,30 s** e terminou antes do longo. | Patch de prefill incorporado na release usada pelo Control Plane. |
| Prefixo de ferramentas estável | No Basalt, canonicalizar as chaves do schema, preservando listas e mensagens, mudou o caso com chaves reordenadas de **5,32 s para 0,93 s**. Reaproveitou **13.982/14.007** tokens e manteve nome e argumentos da função. | Manter normalização no gateway Basalt e testar ordem de ferramentas separadamente. |
| Prefixo vLLM de 64 tokens | A repetição de pedido de cerca de 14K tokens caiu de **2,57 s para 0,94 s** e o reuso subiu de **12.672 para 14.144 tokens**. A leitura fria ficou praticamente igual. | Opção para catálogos estáveis. Conferir acertos, memória e qualidade em cada perfil. |
| Prefill vLLM 1.024 → 2.048 | TTFT frio para cerca de 14K caiu **17,49 → 13,13 s**. Leitura fria de 779.990 caiu **808,31 → 656,81 s**. O lote 4.096 deixou déficit de KV para 1M mesmo a 95% de VRAM. | Usar 2.048 como ponto de comparação para esse perfil. |
| Drafter vLLM | Profundidade 2 trouxe ganho solo de 2,5% numa rodada e perdeu 20,1% de decode mediano no C4. Separar o shard **do mesmo Orca** reduziu o carregamento do draft de **83,69 para 1,52 s**. O MTP 1207 BF16 separado perdeu margem de KV. | MTP de um token para o controle. Sidecar do Orca como opção de recarga. |
| Retenção extra em RAM e paralelismo do SSD | Cotas de 8.192 e 12.288 MiB não mantiveram o 1M em RAM depois da sequência visual e de qualidade. Oito e 16 leitores deram **362,37 e 363,50 MB/s** em blocos disjuntos. | A ronda seguinte foca em sobrepor I/O e inferência. |
| Restore direto dos arquivos | Na amostra, as fases nativas de leitura e cópia somaram **33,76 → 31,68 s** e o pico adicional de RSS da variante foi de cerca de 149 MiB. Curto durante restore ainda esperou **30,50 e 23,50 s**. | Conservar como experimento com menor pressão de RAM. |

[Evolução do Basalt](QWEN4_BASALT_STRATA_L4.md) · [Controle vLLM de prefixo](evidence/qwen4-l4-vllm-prefix64-1m-2026-12-10.json) · [Prefill vLLM](evidence/qwen4-l4-prefill-batch-2026-12-10.json) · [MTP original separado](evidence/qwen4-l4-mtp-sidecar-2026-12-10.json) · [Restore direto](evidence/qwen4-l4-basalt-streamed-restore-2026-12-10.json).

### Último experimento de restauração

O protótipo de preload verificou **1.048.513 tokens** em segundo plano na L4. Uma quebra de linha no retorno `PLOAD pending` fez o adaptador iniciar uma segunda leitura. O processo chegou a **1.001 MiB de RAM livre**, abaixo do piso de 1.024 MiB, e terminou antes das respostas. Os **48,94 s** dessa leitura pertencem à execução com concorrência indevida. [Recibo do protótipo](evidence/qwen4-l4-basalt-async-restore-2026-12-10.json).

As correções versionadas tratam os campos da resposta e reservam RAM uma vez por leitura. Os testes em CPU cobriram admissão de um pedido curto durante espera, serialização de dois leitores longos, devolução da reserva, cancelamento e estado do cache. Passaram **47 verificações de memória**, a suíte do store real em ext4 e **93 testes de protocolo**. A prova na L4 ainda precisa medir o pedido curto durante a leitura real, confirmar que um segundo restore espera sem derrubar o processo e verificar que o snapshot continua recuperável após cancelamento. A release gerenciada permanece na build de controle. [Recibo da reserva](evidence/qwen4-basalt-async-restore-ram-reservation-2026-12-10.json) · [PR #36](https://github.com/aleffita/collabosm/pull/36).

## Qualidade e regressão

| Perfil e condição | AIME 2025 | HumanEval |
| --- | ---: | ---: |
| Basalt 820K após o ajuste de admissão | 4/4 | 12/12 |
| Basalt 1M imediatamente após a rodada longa | 3/4 | 12/12 |
| Basalt 1M em repetição independente do avaliador | 4/4 | 12/12 |
| vLLM 1M com UVA 9 GiB e prefill 1.024 | 3/4 | 12/12 |
| BasinKV com Engram em RAM, visão e MTP | 3/4 | 12/12 |

O avaliador executa os mesmos IDs publicados, com semente 42, temperatura zero e tetos de 4.096 tokens no AIME e 1.024 no HumanEval. O HumanEval verifica as soluções em contêiner sem rede. São amostras de regressão de quatro questões e 12 tarefas. A questão AIME de ID 1 atingiu o teto no Basalt 1M da primeira rodada. Um reteste isolado com teto de 6.144 acertou e terminou após 5.625 tokens. O resultado original foi preservado. A repetição do avaliador registrou 4/4 com término normal nas quatro questões. [Protocolo e reprodução](QWEN4_EVALUATION.md) · [Recibo 1M original](evidence/qwen4-l4-basalt-managed-1m-2026-12-10.json) · [Recibo da repetição](evidence/qwen4-l4-basalt-regression-cli-2026-12-10.json).

O canário visual de oito imagens antigas e uma nova passou nos perfis Basalt, vLLM e BasinKV qualificados. No ensaio misto de 16 ferramentas e nove imagens, três de cinco pedidos livres deram as cores na ordem esperada. Com schema JSON, **5/5** passaram e os quatro turnos quentes reaproveitaram **14.612 tokens** cada, com **0,98–1,77 s** até o primeiro texto. Essa é a evidência para reuso do histórico multimodal e fidelidade nesse canário. [Histórico misto](QWEN4_BASALT_STRATA_L4.md#ferramentas-e-histórico-visual-no-mesmo-prefixo).

Para PT-BR, a investigação documentou a mistura de escritas observada e encontrou uma referência AutoRound calibrada com amostras de português. O card descreve calibração de quantização em outro checkpoint e hardware. O plano de avaliação fixa o Orca, mede idioma na resposta final e inclui ferramentas em PowerShell, WSL, Linux e macOS, além de triagem defensiva de logs. A campanha não promoveu novos pesos de idioma. [Referências e critérios para PT-BR](QWEN4_PORTUGUESE.md).

## Custo e fronteira de Pareto

A taxa vista na L4 nesta campanha foi **2,73 CU/h**. Custo em regime por milhão de tokens gerados = `CU/h × 1.000.000 ÷ (3.600 × vazão agregada)`. A vazão da rajada inclui prefill e decode. Alocação, boot, downloads e tempo ocioso também entram no gasto de conta.

| Perfil L4 e carga | Vazão agregada | TTFT p95 | CU por milhão gerado |
| --- | ---: | ---: | ---: |
| Basalt 820K gerenciado, C4 | 46,87 tok/s | 10,31 s | 16,18 |
| Basalt 1M gerenciado, C4 após leitura longa | 43,90 tok/s | 12,01 s | 17,27 |
| Basalt 1M com SSD, C4 após leitura longa | 29,37 tok/s | 21,45 s | 25,82 |
| vLLM MTP 1, C32 com prefixo compartilhado | 88,54 tok/s | 16,75 s | 8,56 |
| vLLM HiSparse, C32 com pedidos independentes | 96,24 tok/s | 17,21 s | 7,88 |

Dentro da família Basalt, 820K tem menor custo C4 no ensaio e 1M retém mais histórico. A rodada com SSD troca latência e custo por retomada após recarga. Os números C32 do vLLM usam outra composição de tráfego. Uma comparação C4 × C32 precisa preservar a necessidade de concorrência e visão de cada workload. [Rajadas e custo](QWEN4_EVALUATION.md) · [Basalt 1M](evidence/qwen4-l4-basalt-managed-1m-2026-12-10.json) · [Rajada após SSD](evidence/qwen4-l4-basalt-conversation-cache-2026-12-10.json) · [Rajada HiSparse](evidence/qwen4-l4-1m-hisparse-2026-12-09.json).

A fronteira **entre GPUs** continua aberta. Existe um relatório histórico do W4A16 na A100 a 131K, com outro pin do vLLM, e as medidas antigas do repositório na A100-80GB são de Qwen3.8. O `colab-qwen` dá uma referência G4, e os 500 tok/s publicados pelo Basalt correspondem a uma RTX 5090 com outro perfil. A comparação econômica precisa da mesma revisão W4A16, das mesmas cargas e dos mesmos canários por GPU. Uma candidata mais cara empata no custo em regime quando a sua vazão aumenta pelo menos na mesma proporção que a taxa de CU/h. O script de Pareto já existe. [Histórico A100](QWEN4_QUALITY.md) · [Medição antiga de outro modelo](MEASURED.md) · [Referências externas](QWEN4_EVALUATION.md#referências-de-desempenho-da-comunidade) · [Plot de Pareto](../scripts/plot_qwen4_pareto.py).

## Artefatos, Git e referências técnicas

- **Builds reproduzíveis.** O binário Basalt-Ada SM89 foi compilado na VM, empacotado e publicado no GitHub Releases. A build com escalonamento de prefill tem **62.230.669 bytes** e manifestos de integridade. O pack derivado do Orca foi da própria VM para o Hugging Face privado, fixado na revisão `159226e3013b97f8d253ed12e81953cfa95db83a`. O W4A16 privado segue em `a0139e2daef27addbc04bc67d589b35ed56be90c`. O instalador valida origem, revisão, tamanho e SHA-256. [Release SM89](https://github.com/aleffita/collabosm/releases/tag/runtime-basalt-ada-06fd7ec-sm89-grid) · [Recibo de build](evidence/qwen4-l4-basalt-lone-prefill-2026-12-10.json).
- **Nightly vLLM.** A receita fixa o wheel e os artefatos Torch/CUDA/FlashInfer compatíveis com a GPU. O bootstrap evita que o instalador de kernels faça upgrades fora do manifesto. Compilação de runtimes fica na manutenção. O Drive permanece possível como mirror por conteúdo. [Pins e cadeia de instalação](RUNTIME_MEMORY.md#pins-e-cadeia-de-instalação).
- **Trunk.** `main` é o branch padrão. A sequência auditada integrou 36 PRs. O ruleset ativo exige PR, resolução de discussões e `Quality & Governance` com a base atualizada. O mínimo remoto de aprovações humanas está em zero. A CI automática cobre lint, catálogo, patches, testes Linux/Windows, sintaxe Bash e distribuição Python. [Contribuição](../CONTRIBUTING.md) · [Workflow](../.github/workflows/checks.yml) · [CI da PR #36](https://github.com/aleffita/collabosm/actions/runs/48563760569).
- **Pesquisa reaproveitada.** A carga de agentes veio do `colab-qwen`, o Basalt-Ada fornece o alvo SM89, e os canários usam Inspect Evals. O Strata foi analisado na seleção inicial, sem uma nova campanha redundante. O MFlashKV do MiniMax inspira a antecipação de I/O. O método publicado usa seleção treinada com duas camadas de antecedência e uma camada de armazenamento própria, enquanto o protótipo local restaura os blocos existentes do Orca. [Referência colab-qwen](https://github.com/ninehills/colab-qwen) · [Basalt e Strata](QWEN4_BASALT_STRATA_L4.md) · [Artigo do MFlashKV](https://arxiv.org/abs/2612.09588).

## Próximos experimentos e critérios de promoção

1. **Reproduzir a retomada no mesmo perfil e na mesma alocação.** Recriar o fixture de 58.248 linhas e SHA-256 `e07a51169baf674095dbdd5b99ffc8a5863a92a977e4d2d326580483fc5fc4e2`. Após gravar o snapshot, recarregar só o runtime e repetir os mesmos curtos de 36 tokens nos instantes de +7 s e +14 s. Medir TTFT, origem do KV, pressão de RAM e ordem de término contra o controle já documentado. [Probe existente](../scripts/probe_long_context.py) · [Baseline de I/O](evidence/qwen4-l4-basalt-restore-io-2026-12-10.json).
2. **Validar a reserva sob concorrência.** Adicionar um segundo histórico distinto com tamanho que caiba na cota. Confirmar o tamanho efetivo dos dois snapshots antes da recarga. Em outro ensaio, cancelar durante a leitura e recuperar o histórico depois. Exigir marcador, mesmo comprimento validado de prefixo, ausência de leitura duplicada e melhora de TTFT curto antes de promover a build. [Critérios e testes em CPU](evidence/qwen4-basalt-async-restore-ram-reservation-2026-12-10.json).
3. **Preservar a baseline enquanto se mede desempenho.** Triar solo e concorrência na L4 com o `colab-qwen`, manter visão e drafter, e repetir os mesmos quatro AIME, 12 HumanEval e o canário visual em candidatos competitivos. Comparar a configuração e o motivo de parada por amostra. Para Pareto multi-GPU, usar uma alocação por vez e o mesmo W4A16 na L4 e na A100 antes de ensaiar as demais placas. [Avaliador](../scripts/evaluate_qwen4.py) · [Protocolo](QWEN4_EVALUATION.md).
4. **Evoluir o produto com a mesma arquitetura.** CLIProxyAPI segue em planejamento com release fixada e integração de bootstrap. A estimativa de tempo do wizard e a matriz de recuperação após reinício em cada etapa seguem abertas. A análise de PT-BR e de permissões do Windows permanece vinculada a testes com o Harness. [Trabalho futuro](RECONSTRUCTION.md#trabalho-futuro) · [PT-BR e ferramentas](QWEN4_PORTUGUESE.md).
