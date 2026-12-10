# Avaliação do Qwen4 e custo por GPU

As comparações entre GPUs usam o checkpoint privado Orca W4A16 na revisão
`a0139e2daef27addbc04bc67d589b35ed56be90c` com 1.048.576 tokens configurados.
Os ensaios de runtimes na L4 incluem também o Orca Mix-33G, com revisão,
formato de pesos e janela registrados em cada recibo. Os ensaios de qualidade
usam as tarefas publicadas AIME 2025 e HumanEval do Inspect Evals.
[AIME 2025](https://ukgovernmentbeis.github.io/inspect_evals/evals/aime2025/index.html) ·
[HumanEval](https://ukgovernmentbeis.github.io/inspect_evals/evals/humaneval/index.html).

| Medida | Protocolo |
| --- | --- |
| Raciocínio matemático | AIME 2025, 30 questões, acurácia pelo avaliador publicado |
| Programação | HumanEval, 164 tarefas, testes oficiais executados em contêiner sem rede |
| Latência e vazão | Runner colab-qwen em `2bc882644237e667585dae8e8912499b60d0dfeb`, trajetória de quatro turnos e rajadas de 1, 4 e 8 clientes com dois turnos, prefixos-alvo de 4K e teto de 384 tokens de saída por turno |
| Custo | Taxa Colab observada com uma única alocação. Custo por milhão = taxa em CU/h × 1.000.000 ÷ (3.600 × tokens gerados/s) |

Inspect Evals 0.30.0 fixa `math-ai/aime25` em
`563bb8404243c5f09de6ec262f2db674fe5bce9b` e `openai/openai_humaneval` em
`7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`.

Foi definido um limite de 4.096 tokens de saída em AIME e 1.024 em HumanEval, com
temperatura zero e semente 42. AIME usa raciocínio alto e HumanEval usa raciocínio
desativado. Pontuações correspondem a esse protocolo. O runner de cargas é o
publicado por ninehills, com carga dimensionalmente idêntica entre os perfis aqui.
O runner gera material de preenchimento com um salt por cenário para impedir
reuso de cache entre rodadas. A trajetória reaproveita os próprios turnos e
as rajadas compartilham metade do prefixo. [Código do colab-qwen](https://github.com/ninehills/colab-qwen/tree/2bc882644237e667585dae8e8912499b60d0dfeb).

Para cada alteração de runtime, registre o recibo de controle e a diferença
de configuração. Reuse os mesmos corpos, salt, caminho HTTP e IDs do AIME e
do HumanEval sempre que a comparação permitir. Meça TTFT frio e quente, tokens
reutilizados, decode solo e vazão da rajada com os tokens efetivos da rodada.
Em ensaios de janela maior, registre a nova cardinalidade e confirme o marcador
com a entrada preenchida e um pedido curto sobreposto. A tabela de
[Basalt na L4](QWEN4_BASALT_STRATA_L4.md) vincula os controles aos recibos.

Para checar regressão entre candidatos do Basalt, execute as mesmas amostras
do controle de 1M no runtime já carregado. O avaliador fixa a revisão do Orca
Mix-33G para `--profile basalt` e confere a alocação e a configuração ao início
e ao fim de cada suíte. Cada amostra registra acerto, motivo de parada e tokens
gerados. A configuração padrão do avaliador continua sendo o vLLM com W4A16.
[Recibo de controle do Basalt](evidence/qwen4-l4-basalt-conversation-cache-2026-12-10.json).

```bash
uv run --script scripts/evaluate_qwen4.py --profile basalt --suite aime2025 --limit 4 --out /tmp/qwen4-aime
uv run --script scripts/evaluate_qwen4.py --profile basalt --suite humaneval --limit 12 --out /tmp/qwen4-humaneval
```

A repetição desse comando na L4 obteve **4/4 no AIME 2025** e **12/12 no
HumanEval**, em aproximadamente 58 s e 56 s de ponta a ponta. Todas as
questões encerraram com `stop`. A questão AIME de ID 1 usou 3.976 dos
4.096 tokens disponíveis. [Recibo das amostras](evidence/qwen4-l4-basalt-regression-cli-2026-12-10.json).

Os ensaios usam uma GPU por vez. A próxima alocação começa após o Colab confirmar
a liberação da anterior. As comparações de custo usam taxas observadas na conta
e escalas iguais de concorrência. O cálculo inclui prefill e decode no tempo da rajada.
O saldo de uma alocação também incorpora boot, downloads e intervalos entre ensaios.
Uma configuração fica na fronteira quando nenhuma outra, na mesma carga, entrega
maior vazão a custo igual ou menor, ou igual vazão a custo menor. TTFT e qualidade
continuam dimensões de decisão.

## Perfil L4 com Engram em RAM

O vLLM `0.35.0rc1.dev641+g8fd55d77f` registrou Engram FP8 em CPU com
`pinned=True`, 8,68 GiB disponíveis para o KV e pool de 1.225.347 tokens.
A L4 tinha 23.034 MiB físicos de VRAM e 53 GiB de RAM. A configuração usou
KV NVFP4 residente, indexador FP8 (`BLNHC`), 10 GiB de experts em UVA,
MTP de um token, torre visual e até 32 sequências no mesmo processo. A janela
por requisição foi 1.048.576 tokens e as rajadas tiveram entradas efetivas
na ordem de milhares de tokens. [Pin do vLLM e artefatos](../src/collabosm/data/runtime-artifacts.json).

| Clientes | Requisições concluídas | Tokens gerados/s | TTFT p95 | CU por milhão |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2/2 | 11,68 | 17,00 s | 64,93 |
| 4 | 8/8 | 16,05 | 62,65 s | 47,25 |
| 8 | 16/16 | 21,24 | 87,09 s | 35,70 |

A taxa observada foi 2,73 CU/h. Com um cliente, o decode mediano foi 28,29
t/s. A vazão e o custo da tabela incluem o tempo de prefill. A liberação
externa da L4 interrompeu AIME com 15 de 30 amostras registradas. O smoke de
uma tarefa do HumanEval concluiu no contêiner sem rede. Consulte o
[recibo agregado da L4](evidence/qwen4-l4-ram-2026-12-09.json).

A próxima promoção de perfil começa com uma triagem de memória, prefill e
decode. Execute as tarefas completas de qualidade depois que o perfil demonstrar
vazão adequada para o uso pretendido.

## Ajuste na mesma L4

O perfil ajustado usa janela de 1.048.576 tokens, Engram FP8 em RAM, KV NVFP4,
9 GiB de experts em UVA, fração de VRAM de 0,94 e prefill de 1.024 tokens por
lote. Com MTP de um token, o vLLM reportou um pool de 1.157.049 tokens.

| Tokens por proposta MTP | Decode com um cliente | Vazão com um cliente | Vazão com quatro clientes |
| ---: | ---: | ---: | ---: |
| 1 | 29,52 t/s | 20,66 t/s | 38,03 t/s |
| 3 | 22,05 t/s | 16,73 t/s | 31,15 t/s |

Cada requisição da triagem usou 433 tokens de entrada e gerou 128 tokens,
com as mesmas mensagens entre perfis. A vazão inclui o prefill. A configuração
foi reaplicada na mesma alocação, com os arquivos do toolkit reutilizados
por SHA-256. Os dois perfis usaram o mesmo wheel, checkpoint e torre visual.

### Concorrência na mesma alocação

A rajada de prefixo compartilhado usou 430 tokens de entrada e 128 de saída
por chamada. Cada linha corresponde a uma rodada. O mesmo processo atendeu
todos os níveis de concorrência de cada perfil.

| Clientes | MTP 1, t/s agregados | MTP 3, t/s agregados | TTFT p95 com MTP 1 | TTFT p95 com MTP 3 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 20,55 | 18,33 | 1,86 s | 1,83 s |
| 4 | 39,97 | 32,92 | 3,63 s | 3,65 s |
| 8 | 53,65 | 45,48 | 5,67 s | 5,80 s |
| 16 | 67,86 | 58,85 | 9,12 s | 9,48 s |
| 32 | 88,54 | 61,29 | 16,75 s | 44,70 s |

O custo em regime na taxa observada de 2,73 CU/h ficou em **8,56 CU por milhão**
de tokens com MTP 1 na rajada de 32 clientes. Com MTP 3, ficou em **12,37 CU
por milhão** na mesma carga. O perfil ativo ao término foi MTP 1.

Com prefixos distintos, MTP 1 completou as 32 requisições a **83,54 t/s**,
com TTFT p95 de **42,32 s**. Os contadores do runtime registraram zero acertos
de cache durante as rajadas curtas. O perfil usou blocos de cache alinhados a
2.112 tokens. Os contadores, os tokens efetivos e as duas séries completas
estão no [recibo de ajuste na L4](evidence/qwen4-l4-live-2026-12-09.json).

No teste de prefixo alinhado, duas chamadas de 4.142 tokens compartilharam
o início da entrada. O contador registrou 2.112 tokens reaproveitados e o
TTFT passou de 13,22 s para 6,62 s na segunda chamada, com tráfego concorrente.
As rajadas de 430 tokens e o teste de cerca de 2.100 tokens por entrada ficaram
abaixo de um bloco comum e registraram zero acertos.

O perfil ativo acertou **12 de 12** tarefas da amostra HumanEval executada
no sandbox Docker sem rede. A checagem visual identificou as três cores
na ordem esperada. No AIME 2025, acertou **3 de 4** questões da amostra,
com raciocínio alto e limite de 4.096 tokens de saída. Uma geração atingiu
esse limite. São testes de regressão do perfil servido. As suítes completas
contêm 164 e 30 tarefas, respectivamente.

## Comparação de runtimes na L4

| Runtime e pesos | Decode curto na L4 | Contexto com marcador recuperado | Concorrência e Engram |
| --- | --- | --- | --- |
| vLLM HiSparse, Orca W4A16 | 43,992 tok/s, mediana de três streams de 256 tokens medida no cliente | 1.048.550 tokens de entrada | Rajadas 1 → 32 → 1 e oito pedidos concluídos durante o prefill longo. Engram FP8 pinado na RAM. |
| Basalt-Ada gerenciado, Orca Mix-33G | 69,4 e 83,2 tok/s nas duas fases solo da rajada após o ensaio longo | 1.048.514 tokens de entrada | Quatro vagas em pool K8V5, pedido curto concluído durante o prefill, Engram residente e DFlash2. |
| Basalt-Ada SM89, derivado do Orca Mix-33G | 50,8 tok/s no engine em um pedido curto pós-1M. A triagem 32K teve mediana de 57,0 tok/s. | 1.048.423 tokens de entrada | Um slot. O mapeamento residente diminuiu após o prefill longo e não houve comprovação de retenção integral do Engram. |
| llama.cpp b13099, Orca Mix-33G | 12,285 tok/s num ensaio de 52 tokens de entrada e 96 de saída. Outro ensaio, com cache de experts, mediu 11,904 tok/s. | Janela de 1.048.576 reportada por `/props`. O ensaio de preenchimento segue pendente. | Um slot na configuração observada. A residência integral do Engram e a sequência 1 → 8 → 1 seguem pendentes. |
| llama.cpp com BasinKV API v13, Orca Mix-33G | 62,2 tok/s de decode solo na rajada `colab-qwen` com Engram em RAM e MTP nativo | 779.990 tokens de entrada recuperados | Um slot com janela configurada de 819.200, visão BF16 em CPU e KV INT8 em RAM. |

As três primeiras linhas têm janela configurada de 1M e usam métricas de
decode diferentes. O Basalt-Ada usa outro formato de pesos. O
smoke do llama.cpp usa uma carga menor. Compare a vazão de ponta a ponta e o
custo apenas após repetir a mesma carga. Os dados NVFP4 acima mantêm o
prefill no denominador quando reportam CU por milhão de tokens.
[vLLM](evidence/qwen4-l4-1m-hisparse-2026-12-09.json) ·
[Basalt-Ada](evidence/qwen4-l4-basalt-ada-2026-12-09.json) ·
[Basalt-Ada gerenciado](evidence/qwen4-l4-basalt-managed-1m-2026-12-10.json) ·
[llama.cpp b13099](RUNTIME_MEMORY.md#medições-locais-o-que-foi-observado) ·
[llama.cpp com BasinKV](evidence/qwen4-l4-basinkv-2026-12-10.json).

O ensaio de [retomada em disco no Basalt](QWEN4_BASALT_STRATA_L4.md#retomada-de-conversas-com-o-cache-em-disco)
registra a latência de reutilizar o KV em VRAM, remontá-lo da RAM e
lê-lo após recarregar o runtime. A comparação usa o mesmo corpo de
1.048.514 tokens nas quatro medições.

Use o mesmo Orca W4A16 ou um derivado rastreável do Mix-33G em cada candidato.
O alvo operacional é acima de 720 mil tokens, com visão e speculative
decoding no mesmo perfil. O Basalt-Ada gerenciado permite selecionar a janela
de 1M e mantê-la ao trocar de carga. Para comparar candidatos, faça a triagem
curta antes de executar o marcador
longo, a rajada 1 → 8 → 1 e os testes publicados de qualidade. Registre
o método de medição, a taxa de aceitação do drafter, o pico de RAM e VRAM e
a residência do Engram depois do prefill.

O Basalt-Ada com o pack Mix-33G, projetor BF16 e DFlash2 fixados passou
em visão com histórico e recuperou o marcador em **779.990 tokens reais**
no mesmo perfil. A build com commit GDN imediato registrou toda a tabela
Engram na RAM, passou em 4/4 no AIME e 12/12 no HumanEval, e fez **70,72
tok/s de decode solo** na rajada de referência. Um pedido curto apresentado
durante o prefill longo esperou **301,68 s** pelo primeiro token. A
[comparação com a rajada vLLM e os controles Basalt](QWEN4_BASALT_STRATA_L4.md#engram-residente-e-commit-imediato-do-gdn)
mantém essa espera explícita. O número do llama.cpp b13099 na tabela acima
vem de um smoke curto, em carga diferente. O teste separado do MTP
do Orca depende de preparar a cauda `blk.40` como drafter.
[Rota de conversão do Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada/tree/b79df2a0ecbb5140dec2b426f148a41e443b9c69) ·
[Receitas do Colab](../src/collabosm/data/recipes.json).

O BasinKV recuperou o mesmo marcador em **779.990 tokens reais** na L4
com Engram IQ4_NL em RAM, MTP nativo e um slot. Com o mesmo corpo de
entrada, o TTFT frio foi **667,16 s** frente a **656,81 s** do vLLM em
lote 2.048 e **364,55 s** do Basalt. A repetição exata no BasinKV
reusou 779.986 tokens e entregou texto em **3,23 s**. O Engram inteiro
permaneceu na RAM durante e depois da leitura. Na rajada solo do
`colab-qwen`, esse perfil alcançou **62,2 tok/s** de decode mediano e
**5,51 s** até o primeiro texto. O vLLM 2.048 mediu 32,8 tok/s e 5,63 s
no mesmo protocolo, com o Orca W4A16. Cada série teve dois turnos por
agente. O perfil anterior `mmap` do BasinKV mediu 48,5 tok/s e 13,39 s.

Com a tabela em RAM e o MTP ligado, o BasinKV acertou **3/4 no AIME**,
**12/12 no HumanEval** e as três cores em uma conversa com oito imagens
no histórico e uma nova. O template do GGUF devolveu HTTP 500 quando
o avaliador pediu `reasoning_effort=off` com o modo de raciocínio ainda
ativo. O avaliador passou a desabilitá-lo explicitamente para HumanEval.

O perfil BasinKV com dois slots de 819.200 tokens, nove camadas de
experts em CPU e microbatch 64 no draft alternou de um para dois clientes
e de volta para um na mesma instância. Na rajada `colab-qwen`, o decode
mediano foi **47,15 → 32,80 → 48,01 tok/s por stream**, com **8/8
pedidos concluídos**, canários isolados e TTFT p95 de **15,21 s** no
trecho com dois clientes. Em outro ensaio, um pedido de 36 tokens
enviado durante a leitura de 32.720 tokens levou **27,38 s** até o
primeiro texto e terminou depois do pedido longo. O perfil preserva
a capacidade configurada de cada slot. A recuperação acima de 720K
continua medida no perfil de um slot.
[BasinKV](evidence/qwen4-l4-basinkv-2026-12-10.json) ·
[vLLM](evidence/qwen4-l4-prefill-batch-2026-12-10.json) ·
[Basalt](evidence/qwen4-l4-basalt-eager-ple-2026-12-10.json).

## Referências de desempenho da comunidade

O Basalt publica **500 t/s de decode em conversa** numa RTX 5090 a 400 W com
DFlash 2, cache KV INT8, contexto configurado de 262.144 tokens e um cliente.
O colab-qwen publica sua configuração de 1M para o Colab G4, com RTX PRO 6000
Blackwell. Cada medida pertence ao hardware, ao formato de pesos, ao engine e
à carga usados na execução. [Basalt no commit consultado](https://github.com/jesdga95/basalt/blob/a26a40e8b6ada83f375556c59f328935cac219a8/docs/models/qwen4-35b-a3b.md) ·
[colab-qwen no commit consultado](https://github.com/ninehills/colab-qwen/tree/2bc882644237e667585dae8e8912499b60d0dfeb).

O vLLM pinado aceita uma tabela de profundidade especulativa por tamanho do
lote. Projetos como TableTune medem essa tabela, e o rastreador do vLLM registra
regressões de determinadas combinações entre MTP, tabela dinâmica e CUDA graphs.
A validação local usa profundidades fixas no mesmo checkpoint antes de testar
uma tabela dinâmica própria. [Configuração no vLLM pinado](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/config/speculative.py#L526) ·
[TableTune](https://github.com/asm582/tabletune/tree/38170878d901cb06f696a122a0b4140a3d365f02) ·
[vLLM #49548](https://github.com/vllm-project/vllm/issues/49548).

## Latência do Qwen4 com ferramentas no Harness

Comparei o perfil de 960.000 tokens (lote 1.024, 9 GiB de experts em UVA) com
o de 820.000 (lote 2.048, 7,5 GiB em UVA). Ambos na mesma L4, via Responses,
com KV NVFP4, Engram em RAM, MTP de um token, visão ativa e 32 sequências máximas.
Cada pedido teve 14.182 tokens de entrada, incluindo 16 definições de ferramentas,
e 128 tokens de saída. Cada série começou com cache frio e repetiu o prefixo duas vezes.

| Medida | 960.000 | 820.000 |
| --- | ---: | ---: |
| Tempo até o primeiro token, cache frio | 17,66 s | 12,16 s |
| Tempo até o primeiro token, mediana com cache quente | 2,64 s | 2,05 s |
| Decode de uma conversa, mediana das três chamadas | 31,00 tok/s | 34,56 tok/s |
| Prefixo reaproveitado por chamada quente | 12.672 tokens (89,4%) | 12.672 tokens (89,4%) |

O primeiro pedido começa sem cache, o que reduz a média de cache de dois turnos
para cerca de 44,7%. A repetição do prefixo reaproveitou seis blocos completos de
2.112 tokens. Os ajustes de memória e lote foram aplicados juntos, portanto o
resultado mede o perfil como um todo. A janela de 820.000 foi anunciada pelo runtime
e conferida pelo gateway. O ensaio de latência usou o prefixo de 14 mil tokens.
[Recibo do perfil multimodal](evidence/qwen4-l4-multimodal-capabilities-2026-12-10.json).

### Decode solo e com quatro conversas

Na mesma L4, a série via Responses alternou um pedido, um pedido, quatro
pedidos simultâneos e um pedido. Cada entrada teve 14.186 tokens, incluindo
16 definições de ferramentas, e todos os perfis usaram 820.000 tokens
configurados, visão, Engram em RAM e até 32 sequências.

| Perfil | Decode solo, mediana | Decode por conversa em C4, mediana | TTFT quente solo, mediana |
| --- | ---: | ---: | ---: |
| MTP 1, 7,5 GiB UVA | 34,03 tok/s | 23,05 tok/s | 1,89 s |
| MTP 2, 7,5 GiB UVA | 34,87 tok/s | 18,41 tok/s | 1,68 s |
| MTP 1, 7,25 GiB UVA | 35,21 tok/s | 22,57 tok/s | 1,85 s |

MTP 1 foi mantido como profundidade de referência porque o ganho isolado
com MTP 2 foi de 2,5% e a mediana de decode em C4 caiu 20,1%. A mediana
de decode inclui os streams com saída textual. Uma chamada da rajada MTP 1
emitiu apenas argumentos de uma função e terminou mais cedo. O recibo
guarda os resultados desse stream para interpretar a vazão agregada.
[Recibo da comparação MTP](evidence/qwen4-l4-mtp-depth-2026-12-10.json).

O perfil com 7,25 GiB de UVA ficou ativo após três checagens visuais,
incluindo oito imagens no histórico e uma nova. O runtime registrou
7,34 GiB de parâmetros na RAM e 865.555 tokens de KV na GPU. A amostra
mostrou ganho pequeno em decode solo, com menos folga de KV. Os pedidos
de 14.186 tokens mediram a latência e o decode; a janela de 820.000
tokens foi conferida na configuração.

### Estabilidade do prefixo de ferramentas

No perfil de 820.000 tokens, o Qwen4 servido foi consultado em inglês pelo
DeepSeek Harness ACP. O modelo leu um resumo dos recibos no workspace do
ensaio e sugeriu investigar a ordem das ferramentas e das chaves de seus
esquemas, além do reaproveitamento de imagens. Essas sugestões deram origem
aos ensaios abaixo. [DeepSeek Harness ACP](https://github.com/deepseek-ai/deepseek-harness/tree/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/acp/acp).

| Variação em Responses | Tokens reaproveitados | TTFT |
| --- | ---: | ---: |
| Prefixo frio, 16 ferramentas | 0 | 11,584 s |
| Mesmas ferramentas e mesma ordem em três turnos | 12.672 em cada | 1,792–1,802 s |
| Ordem das chaves invertida nos esquemas | 0 | 11,591 s |
| Ordem das ferramentas invertida | 0 | 11,638 s |

O teste variou a última mensagem em todas as chamadas. A ordem das chaves
também alterou a contagem de entrada, de 14.169 para 14.009 tokens. O cache
voltou a funcionar ao restaurar a ordem inicial. Esse perfil vLLM
reutiliza o prefixo quando o cliente mantém a ordenação do catálogo.
[Recibo da estabilidade do prefixo](evidence/qwen4-l4-tool-prefix-2026-12-10.json).

O controle de 1M reutilizou a mesma sequência de seis pedidos Responses.
A variante alterou apenas a unidade de correspondência para 64 tokens e
habilitou o checkpoint Mamba de prefixo compartilhado. Ambas mantiveram
9 GiB de UVA, prefill de 1.024, KV NVFP4, MTP de um token, visão e
32 sequências. [Suporte ao checkpoint híbrido no pin](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/docs/features/automatic_prefix_caching.md#hybrid-mamba-models).

| Perfil 1M | TTFT frio | TTFT quente mediano | Prefixo estável reutilizado |
| --- | ---: | ---: | ---: |
| Unidade padrão | 17,68 s | 2,57 s | 12.672 / 14.165 tokens |
| Unidade 64 e checkpoint compartilhado | 17,72 s | 0,94 s | 14.144 / 14.165 tokens |

A mediana quente cobre três pedidos por configuração e mede o primeiro
evento de texto no cliente. A variante reutilizou mais 1.472 tokens e
reduziu a mediana quente em 63,6%. Reordenar chaves dos esquemas ou a lista
das ferramentas continuou zerando o cache nos dois perfis. A janela de
1.048.576 foi conferida em `/v1/models` e o pool da variante anunciou
1.159.058 tokens de KV. O replay de latência tem 14 mil tokens de entrada.
[Recibo do ensaio pareado de 1M](evidence/qwen4-l4-vllm-prefix64-1m-2026-12-10.json).

No Basalt, o gateway usa uma ordem estável para as chaves dos objetos
de função e preserva as listas. Com o mesmo fixture e `tool_choice=auto`,
o pedido com as chaves invertidas caiu de **5,32 s para 0,93 s** e passou
a reaproveitar **13.982 de 14.007 tokens**. A primeira leitura do catálogo
nesse perfil levou 5,30 s. A chamada forçada conservou os argumentos em
Responses e em Chat Completions.
[Recibo do Basalt gerenciado](evidence/qwen4-l4-basalt-lone-prefill-2026-12-10.json).

A variante fez **2/4 e 3/4** no AIME e **12/12** no HumanEval. Uma
questão atingiu o teto de 4.096 tokens nas duas repetições do AIME. A
referência de 1M fez 3/4 e 12/12. O canário de duas imagens passou. Com
oito imagens no histórico e uma nova, o pedido com rótulos explícitos e
raciocínio baixo recuperou as três cores. O pedido posicional mais curto
errou, e as repetições visuais abaixo de 700 tokens não registraram
tokens de cache reaproveitados. Os resultados qualificam a redução de
TTFT de prefixos de texto estáveis nesse perfil.

O perfil de 64 tokens também recuperou o marcador em **779.990 tokens reais**,
com **808,31 s** até o primeiro token a frio. O turno seguinte alterou a
pergunta final, reaproveitou **779.968 tokens** segundo os contadores do
engine e entregou o primeiro token em **3,27 s**. A janela configurada foi
1.048.576 em ambos. A aceitação da rodada longa depende do prompt e da
capacidade do KV, que o teste mediu para esse caso. O log registrou o
Engram FP8 pinado na RAM. Durante o prefill frio, outro pedido de 30
tokens concluiu com **2,49 s** de TTFT. O Basalt processou o mesmo prompt
longo em **364,55 s**, com **301,68 s** de TTFT para seu pedido curto
concorrente de 33 tokens.
[Recibo vLLM, incluindo os deltas de cache](evidence/qwen4-l4-vllm-prefix64-1m-2026-12-10.json) ·
[Recibo Basalt com concorrência](evidence/qwen4-l4-basalt-eager-ple-2026-12-10.json).

### Checagem curta de qualidade

O runner Inspect Evals 0.30.0 avaliou as quatro primeiras questões do
AIME 2025 com raciocínio alto e as 12 primeiras tarefas de HumanEval
com raciocínio desligado e contêiner sem rede. Foram usados temperatura
zero, semente 42 e os mesmos tetos de 4.096 e 1.024 tokens, respectivamente.
O avaliador grava ID, pontuação, motivo de término e tokens gerados por
questão. Compare os mesmos IDs com o recibo anterior para identificar
regressões mesmo quando o placar agregado permanece igual. Um término
`max_tokens` registra que a amostra atingiu o teto do protocolo.

| Perfil L4 | AIME 2025 | HumanEval |
| --- | ---: | ---: |
| 1M, UVA 9 GiB, prefill 1.024 | 3/4 | 12/12 |
| 820K, UVA 7,25 GiB, prefill 2.048 | 1/4 e 2/4 na repetição | 12/12 |

Na rodada de 820K, a questão de índice 1 consumiu os 4.096 tokens em
raciocínio. As duas outras respostas incorretas terminaram normalmente.
O placar variou entre duas rodadas na mesma configuração. Os dois
ficaram abaixo do recibo anterior. Preserve o perfil 1M como referência de
qualidade e compare as diferenças de configuração em um ensaio pareado.
[Recibo da checagem](evidence/qwen4-l4-quality-gate-2026-12-10.json) ·
[Recibo anterior](evidence/qwen4-l4-live-2026-12-09.json).

## Imagens em conversas longas

O Harness admite imagens por mensagem e mantém os anexos como referências
duráveis. A edição Desktop 0.2.2-rc.5 instalada traz o padrão de 20 imagens
por mensagem. Na compactação, o cliente preserva o log original da sessão
e troca parte do histórico enviado ao modelo por um resumo.
[Armazenamento de anexos](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/docs/subsystems/attachment.md) ·
[Compactação do Harness](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/compaction/README.md).

O adaptador pi-ai instalado usa por padrão até 50 imagens e 20 MiB de imagens
em base64 por pedido. Ao atingir esse orçamento, o Harness pode manter
referências para anexos antigos e continuar com as imagens recentes no contexto
visual. A substituição de uma imagem antiga encerra o reaproveitamento do prefixo
a partir da posição alterada.
[Orçamento do adaptador pi-ai](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/llm/llm-pi-ai/README.md) ·
[Política de offload de imagens](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/compaction/compaction-image-offload/README.md).

A contagem do vLLM se aplica à requisição completa, somando os turnos
reenviados. As receitas Qwen4 deixam a contagem de imagens no valor nativo
do vLLM pinado, 999. O contexto e o orçamento de memória continuam
valendo para as imagens que chegam ao encoder.
[Configuração multimodal no vLLM pinado](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/config/multimodal.py).

Na L4, o alias `Qwen4` em Responses identificou a primeira e a oitava
imagens do histórico e a nova imagem do turno atual. A chamada enviou nove
imagens e emitiu o primeiro token em 1,70 s. O cenário também passou com
duas imagens no turno atual e com uma imagem antiga seguida de uma nova.
Em um perfil ACP isolado da instalação do Harness, três turnos na mesma
sessão geraram dois resumos completos no log. O último identificou a nova
imagem e recuperou o marcador original. O teste usou uma janela menor no
cliente e um limiar de compactação próprio para exercitar o fluxo em três turnos.
O runtime continuou com a janela de 820.000 tokens.

## Delegação no DeepSeek Harness

No Desktop 0.2.2-rc.5, o preset Minimal pode expor o quadro Team quando o
modo de equipe está ligado. O preset Standard também expõe `subagent`,
`subagent_fork` e as ferramentas de controle dos agentes. A trajetória
do teste com Qwen4/Responses mostrou apenas as ferramentas do quadro.
O primeiro `claim` reservou a tarefa para o lead e avançou sua revisão.
A nova tentativa foi recusada porque a tarefa já estava em andamento.
[Contrato do quadro Team](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/team/agent-team/README.md) ·
[Composição Standard](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/bundle/web-app/presets/standard.patch.yml).

## Ensaios e próximos controles na L4

1. **TTFT frio.** Repetir o prefixo de 14.182 tokens com lotes de prefill
   de 2.048 e 4.096, com o mesmo contexto, offload, visão e MTP. Medir
   TTFT isolado e a latência de decode quando um prefill concorre com uma
   conversa quente. Lotes maiores elevam a memória de ativações, então
   a capacidade efetiva do KV também precisa entrar no recibo.
   [Ajuste de chunked prefill](https://docs.vllm.ai/en/stable/configuration/optimization/#performance-tuning-with-chunked-prefill).
2. **TTFT quente com prefixo compartilhado.** A medição pareada de 1M
   acima confirmou o reaproveitamento adicional com a unidade de 64.
   A unidade precisa dividir os tamanhos dos blocos de todos os grupos.
   Meça em seguida a pressão de cache com vários prefixos e uma leitura
   longa concorrente na variante.
   [Cache de prefixo híbrido no pin](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/docs/features/automatic_prefix_caching.md#hybrid-mamba-models).
3. **Decode solo.** O [ensaio com MTP 1 e MTP 2](evidence/qwen4-l4-mtp-depth-2026-12-10.json)
   já mede aceitação, decode e vazão por conversa em C1 e C4 com 32
   sequências disponíveis. MTP 2 teve ganho pequeno em C1 e perdeu vazão
   por conversa em C4. Antes de aumentar a profundidade, meça a captura
   CUDA separadamente, com os mesmos limites de KV e placement.
   [Qwen4 no vLLM](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-04-qwen4-35b-a3b.md) ·
   [Tamanhos de captura no pin](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/config/compilation.py).
4. **Basalt-Ada.** O [pack preparado na VM](QWEN4_BASALT_STRATA_L4.md#engram-residente-e-commit-imediato-do-gdn)
   já tem visão, DFlash2, residência da PLE e medição pareada. Use o mesmo
   pack para a comparação do scheduler e preserve a prova de latência curta
   durante prefill longo. O perfil de frequência de experts pode ser testado
   em outro controle, com conversas e ferramentas representativas.
   [Conversão de packs no Basalt-Ada pinado](https://github.com/KurrynDev13/Basalt-Ada/blob/b79df2a0ecbb5140dec2b426f148a41e443b9c69/README.md#1-converting-gguf-to-a-basalt-pack).

Para pesquisa adicional de cache híbrido, FlashStates preserva estados
recorrentes nos pontos de retomada e coordena sua retenção com as páginas
KV. PrefixChain explora a redundância entre checkpoints recorrentes.
Os resultados publicados usam outros modelos e ambientes. Na L4,
o primeiro controle é o checkpoint híbrido que já existe no vLLM pinado.
[FlashStates](https://flashstates.ai/) · [PrefixChain](https://arxiv.org/abs/2611.40264).

Para reduzir o recarregamento de perfis, o índice do W4A16 na VM mostrou
2.333 tensores MTP num shard de 559.911.320 bytes, entre 16 shards com
42.308.206.794 bytes ao todo. O Qwen4Exp MTP atual descarta os tensores do
modelo-alvo depois que a iteração por shards já começou. O patch reaproveita
a mesma classificação no filtro do loader. Ele se aplica ao arquivo do
wheel pinado e concordou com a classificação atual nos **96.109 nomes**
do índice. A verificação usou os metadados do checkpoint e uma cópia
temporária do código na VM. O log da variante de cache registrou 162,11 s
na primeira iteração de pesos e 83,69 s na segunda, dedicada ao MTP. A
medição seguinte usou [o shard original isolado](#mtp-orca-em-um-shard-separado),
com o suporte a diretórios de draft já presente no vLLM. O patch de filtro
fica registrado como alternativa para carregamento integrado.
[Patch do filtro de shards](evidence/vllm-qwen4-mtp-shard-filter-2026-12-10.patch) ·
[Loader no pin](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/model_executor/model_loader/default_loader.py) ·
[Classe MTP no pin](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/models/qwen4_exp/nvidia/mtp.py).

O checkpoint Orca W4A16 pinado é de 6 de dezembro e a Qwen publicou o
MTP 1207 no dia seguinte. A revisão oficial contém 31 tensores MTP BF16
em três shards, com 1.717.249.536 bytes de dados MTP. O pin do vLLM
aceita um `model` separado na configuração de MTP e resolve a quantização
do drafter a partir de sua própria configuração. O verificador continua
usando o alvo Orca. O tamanho adicional do drafter pode reduzir o espaço
do KV. Meça a aceitação por posição e confira a capacidade do pool
antes de comparar vazão. Um enxerto W4A16 publicado em outro checkpoint
mostrou melhora na aceitação, que precisa ser repetida no Orca.
[MTP 1207 oficial](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) ·
[Configuração especulativa no pin](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/config/speculative.py) ·
[Enxerto comunitário em W4A16](https://huggingface.co/jeonghyeon00/Qwen4-35B-A3B-W4A16-FP8PLE-MTP-Updated).

O ensaio do MTP oficial extraiu apenas os 31 tensores em um safetensors
separado na VM. A validação conferiu SHA-256 dos três arquivos de origem.
O Control Plane aplicou a configuração mantendo o alvo privado. O vLLM
resolveu o drafter em BF16 e carregou seu arquivo em **5,28 s**. Depois
da captura CUDA, restaram **6,49 GiB** de KV contra **6,87 GiB** pedidos
pela janela de 1.048.576. O engine estimou um máximo de **988.416 tokens**
nesse perfil. O ensaio de vazão usa 960.000 tokens para dar margem ao pool.
[Recibo dos pesos e da tentativa de 1M](evidence/qwen4-l4-mtp-1207-2026-12-10.json).

No controle pareado de 960.000 tokens, ambos os drafters completaram
10/10 pedidos e passaram os cinco testes de isolamento da carga `burst`
do `colab-qwen`. O aceite por proposta foi praticamente igual. A carga
preserva o mesmo alvo, GPU, cache NVFP4, prefixo de 64, profundidade de
draft e limite de sequências.

| Medida na mesma L4 | MTP Orca embutido | MTP 1207 BF16 separado |
| --- | ---: | ---: |
| Carregamento do draft | 86,89 s | 5,16 s |
| Capacidade do pool KV | 1.160.000 tokens | 994.000 tokens |
| C1 decode mediano | 32,01 tok/s | 29,69 tok/s |
| C1 TTFT mediano | 8,36 s | 7,96 s |
| C4 TTFT p95 | 34,37 s | 35,21 s |
| C4 vazão agregada com prefill | 12,14 tok/s | 14,22 tok/s |
| Aceitação do MTP | 710/849 | 641/769 |

Essa rodada tem dois turnos por cliente. O MTP 1207 BF16 fica como
experimento, pois o pool perdeu 166 mil tokens e a taxa de aceitação se
manteve. O ganho de boot justifica medir o **próprio MTP Orca num
diretório separado**, reaproveitando o shard W4A16 da mesma revisão.
[Recibo da carga pareada](evidence/qwen4-l4-mtp-1207-2026-12-10.json).

### MTP Orca em um shard separado

O vLLM carregou os 2.333 tensores MTP originais a partir de um diretório
com um hardlink para o shard W4A16. Na mesma L4 e com a janela de
1.048.576, o tempo registrado pelo carregador do drafter caiu de
**83,69 s para 1,52 s**. O carregamento dos pesos do alvo levou **152,81 s**
e o pool ficou em **1.159.058 tokens**. A economia de 82,17 s corresponde
ao carregamento do draft. As demais etapas do boot continuam presentes.

Na carga de agentes de referência, o diretório separado completou 10/10
pedidos com isolamento e aceitou 635 de 745 propostas do MTP (85,2%).
O decode solo mediano foi 32,1 tok/s contra 30,3 no controle embutido.
Em C4, a vazão agregada com prefill foi 12,6 tok/s contra 14,3 e o TTFT
p95 foi 40,34 s contra 32,97 s. As trajetórias geradas mudaram o total de
tokens de entrada e saída; a série curta serve para triagem, e o ganho
confirmado dessa mudança é o tempo de recarga.

O pedido do Harness com 16 ferramentas e 14.165 tokens teve TTFT frio
de 17,52 s. Os três turnos com prefixo estável reaproveitaram 14.144
tokens e o TTFT mediano ficou em 0,94 s, próximo do controle embutido.
Mudar a ordem das ferramentas ou das chaves eliminou o hit nos dois
perfis. [Recibo do MTP original separado](evidence/qwen4-l4-mtp-sidecar-2026-12-10.json).

Os controles mantiveram **12/12 no HumanEval** e recuperaram as três
cores esperadas em Responses com oito imagens no histórico e uma nova.
No AIME, o diretório separado acertou **2/4** (questões 0 e 2), igual à
primeira rodada do controle. O controle embutido acertou 3/4 na repetição,
com acerto adicional na questão 3. A questão 1 atingiu o limite de 4.096
tokens nas três rodadas. O diretório separado fica disponível como opção
de recarga rápida. A receita de referência usa o MTP embutido.

O [script de preparação](../scripts/prepare_qwen4_mtp_sidecar.py) roda na
VM com o snapshot já baixado. Ele confere a revisão e os dois hashes,
cria o diretório por staging e reaproveita um hardlink existente. Informe
o diretório retornado em `overrides.draft_model` ao aplicar a receita
vLLM com MTP. O arquivo de pesos continua associado à revisão original.

```bash
python3 prepare_qwen4_mtp_sidecar.py \
  /content/models/qwen4-orca-w4a16-vllm \
  /content/models/qwen4-orca-mtp-embedded-a0139e2
```

### Orçamento de prefill na janela de 1M

O ensaio mantém o mesmo MTP original separado, cache NVFP4, unidade de
prefixo 64, Engram em RAM e até 32 sequências. O limite de lote é o único
campo alterado no Control Plane. O perfil anterior de 820.000 tokens
usava também outro volume de experts em UVA. Esta comparação mantém os
9 GiB de UVA, o limiar adaptativo de prefill longo de 256 e a janela de
1.048.576 dos dois lados.
[Controle de 820.000 tokens](#latência-do-qwen4-com-ferramentas-no-harness) ·
[Prefill em chunks no vLLM pinado](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/docs/configuration/optimization.md#performance-tuning-with-chunked-prefill).

Com lote 4.096 e utilização de GPU de 0,94, o planejador concluiu a
captura CUDA com **6,81 GiB** de KV disponíveis contra **6,87 GiB**
necessários. Estimou capacidade de **1.041.216 tokens**. Essa variante
falhou no boot com a janela exata de 1.048.576. A mesma alocação serviu
à tentativa seguinte de lote 2.048.

O reteste de 4.096 aumentou a utilização para 0,95. O pool após captura
subiu para **6,85 GiB**, com capacidade estimada de **1.047.552 tokens**.
O limite configurado ainda excedeu a capacidade estimada em 1.024 tokens.
Para a janela exata, o perfil foi recuperado com lote 2.048 e utilização
de 0,94.

O lote 2.048 iniciou com **1.134.952 tokens de capacidade KV** e reduziu
o TTFT visível a frio de **17,49 s para 13,13 s** no mesmo pedido de
14.167 tokens. Os turnos quentes reutilizaram 14.144 tokens e continuaram
abaixo de 1 s. Na repetição, algumas requisições atingiram o limite de
saída sem texto visível. O recibo preserva essas medições sem atribuir
TTFT de texto a elas.

| Carga `burst` do `colab-qwen` | Lote 1.024 | Lote 2.048 |
| --- | ---: | ---: |
| C1 TTFT mediano | 7,91 s | 5,63 s |
| C1 decode mediano | 32,1 tok/s | 32,8 tok/s |
| C4 TTFT p95 | 40,34 s | 25,37 s |
| C4 vazão agregada com prefill | 12,6 tok/s | 17,0 tok/s |
| Pedidos concluídos | 10/10 | 10/10 |

A compilação CPU do BasinKV estava em execução durante a rajada de
2.048. As duas séries usaram os mesmos parâmetros da carga, com dois
turnos por agente, e as trajetórias tiveram volumes diferentes de saída.
[Recibo do orçamento de prefill](evidence/qwen4-l4-prefill-batch-2026-12-10.json).

Na leitura fria do mesmo corpo de **779.990 tokens**, o lote 2.048
recuperou o marcador em **656,81 s**, ante **808,31 s** no controle de
1.024. Durante a leitura, um pedido independente de 50 tokens recebeu
seu primeiro texto em **2,82 s** e recuperou o marcador. A repetição
exata do corpo longo teve **3,72 s** de TTFT, com **779.968 tokens**
reaproveitados pelo contador do engine e três pedidos concluídos no total.
Os pedidos concorrentes e quentes dos dois ensaios têm corpos distintos.
A janela de 1.048.576 é a capacidade configurada desse perfil, e os
779.990 tokens são a entrada de fato recuperada nesta rodada.
[Recibo do ensaio](evidence/qwen4-l4-prefill-batch-2026-12-10.json) ·
[Controle de lote 1.024](evidence/qwen4-l4-vllm-prefix64-1m-2026-12-10.json).

## Reprodução

```bash
uv run --script scripts/evaluate_qwen4.py \
  --reference /mnt/d/repos/colab-qwen --out /mnt/d/tmp/qwen4-evals/L4-RAM
uv run --script scripts/plot_qwen4_pareto.py \
  /mnt/d/tmp/qwen4-evals/L4-RAM /mnt/d/tmp/qwen4-evals/A100-RAM \
  --out /mnt/d/tmp/qwen4-evals/pareto
```

Para medir o prefixo de ferramentas via Responses, use o mesmo `--tag`
entre os perfis após cada recarga. Use uma tag inédita se o runtime já
tiver recebido a carga. O recibo inclui o hash do corpo de cada pedido,
inclusive quando apenas a ordem das chaves muda.

```bash
python3 scripts/probe_qwen4_tool_prefix.py --tag sidecarprefillpair
```

O benchmark usa um runtime já iniciado pelo Control Plane. O arquivo de resultado
guarda a configuração efetiva e os recibos deixados pelo protocolo. Para HumanEval,
o WSL deve conseguir acessar o Docker Engine. Logs completos ficam no diretório
local do ensaio. Publique somente medidas agregadas e metadados necessários para
reproduzir a comparação.
