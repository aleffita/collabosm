# Basalt, Basalt-Ada e Strata para Qwen4 Orca na L4

Pesquisa iniciada em 2026-12-09. O perfil gerenciado Basalt-Ada reúne
Engram em RAM, DFlash2, visão e quatro vagas na L4. A baseline de 820.000
tokens e o ensaio gerenciado de 1.048.576 estão registrados abaixo. A
referência histórica vLLM HiSparse recuperou o marcador em 1.048.550 tokens,
atendeu oito pedidos curtos sobrepostos e alternou 1 → 32 → 1, com 43,992
tok/s de decode solo. A leitura de contexto cheia dessa referência usou
MTP e visão desligados. [Recibo vLLM](evidence/qwen4-l4-1m-hisparse-2026-12-09.json).

## Veredictos

| Backend | Evidência para SM89/L4 | Decisão |
| --- | --- | --- |
| Strata upstream v0.2.29 | Artefato oficial Linux x86-64/CUDA 13 fixado no histórico, com SM89, Qwen4, API OpenAI, pool de slots, PLE, visão, MTP e DFlash2. | Priorizar o Basalt-Ada nas comparações com vLLM e llama.cpp. |
| Basalt upstream v0.7.2 | **Não elegível como binário SM89.** Há release Linux x86-64, mas o upstream é voltado a Blackwell e a configuração de arquitetura dessa revisão limita o build a SM120/SM121. | Não usar os resultados ou binário do G4 como prova L4. |
| Basalt-Ada | **Mix-33G com 1.048.514 tokens de entrada**, Engram em RAM e quatro vagas no processo gerenciado. | Manter o controle de 820K e oferecer a janela cheia no wizard. |

## O que a referência Basalt demonstra

[`ninehills/colab-qwen@2bc8826`](https://github.com/ninehills/colab-qwen/tree/2bc882644237e667585dae8e8912499b60d0dfeb)
tem um commit público, de 2026-12-08. O README e o
[script de inicialização](https://github.com/ninehills/colab-qwen/blob/2bc882644237e667585dae8e8912499b60d0dfeb/scripts/start_best_basalt_1m.sh)
declaram G4 RTX PRO 6000 Blackwell, SM120, cerca de 95,6 GiB, Basalt `main`
`>=889c97f7b`, pack NVFP4 `jesdga/Qwen4-35B-A3B-Basalt`, KV int8 e DFlash2.
O script pede contexto 1.048.576, 16 slots e `--max-running 16`; os cenários
relatados incluem burst até C=8 e recuperação em 218.196 tokens. Não há nessa
evidência um prompt real de 1M nem medição em L4/SM89. Não extrapolar os números
do Blackwell. O repositório de referência não declara licença.

O [Basalt v0.7.2](https://github.com/jesdga95/basalt/releases/tag/v0.7.2)
publica Linux x86-64, mas sua
[configuração de arquitetura no commit da release](https://github.com/jesdga95/basalt/blob/c696074aa19b348df8efcdf2ce5da31f3a61293e/cmake/target_arch.cmake)
aceita apenas SM120/SM121. O fork
[Basalt-Ada@b79df2a](https://github.com/KurrynDev13/Basalt-Ada/tree/b79df2a0ecbb5140dec2b426f148a41e443b9c69)
e o [upstream Basalt](https://github.com/jesdga95/basalt/tree/c696074aa19b348df8efcdf2ce5da31f3a61293e)
são MIT. Basalt-Ada tem alvo explícito SM89, build Linux, `qwen4exp`, 1M declarado, visão,
MTP e DFlash2. Seu README registra testes Qwen4 até 508K em RTX 4070 SUPER; isso
é suporte de código, não validação de 1M na L4.

O conversor Basalt-Ada tem entrada GGUF Qwen4 e conserva tensores quantizados no
segmento GGUF; suas conversões densas precisam ser lidas no recibo. O fluxo de
safetensors descrito pelo upstream é para NVFP4, FP4-Local e MXFP4, não declara
suporte direto ao `compressed-tensors` W4A16 privado. Para evitar uma mudança de
checkpoint, priorizar o Orca Mix-33G exato. Se uma conversão/requantização do
Orca for necessária, registrar saída, ferramenta, parâmetros, hashes e licença
como artefato derivado separado.

## Strata: binário, slots e limites de comparação

O [Strata v0.2.29](https://github.com/Niko1221/Strata/releases/tag/v0.2.29)
publica `strata-q4-lite-0.1.77` Linux x86-64/CUDA 13 e `strata-control-0.1.77`;
os tamanhos, hashes, SM89, driver mínimo 580.65 e GLIBC 2.34 estão no registro
de runtimes acima. O [upstream Strata](https://github.com/Niko1221/Strata/tree/3f72fa282604d2405e00a73c928c5076bc0c0df0)
é MIT. O [guia Qwen4 fixado](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/docs/QWEN4_35B.md)
documenta GGUF ou pack `.strata`, PLE em RAM/mmap, visão e drafters MTP/DFlash2. A família é servida
por APIs HTTP compatíveis; Responses permanece stateless na revisão analisada.
O pin não exige build local.

Strata upstream não é intrinsecamente single-slot: a documentação Qwen4 mostra
4/8 slots e testes de oito streams. No exemplo publicado, 1M é o pool **total**
para oito streams (131.072 posições por stream), em 3×V100; outra execução
registrou recuperação em 1.035.830 tokens nessa configuração histórica. Isso
não valida a L4. A mesma documentação diz que o interleaving de subprefill e
decode de continuous batching ainda não estava implementado naquele snapshot.
Portanto distinguir slots/multiplexação do scheduler contínuo do vLLM. O perfil
do adapter neste checkout define `STRATA_QWEN4_PARALLEL_SLOTS=1`; é uma escolha
do adapter, não um limite geral do engine. Imagem, MTP e 32 pedidos precisam de
smokes próprios; a concorrência de imagens não deve ser inferida de suporte
multimodal do modelo.

O metadado da revisão Orca fixada declara Apache-2.0; a leitura autenticada
prévia consta em [RUNTIME_MEMORY.md](RUNTIME_MEMORY.md). O HF restringiu a leitura
direta do card nesta investigação, então preservar a cópia de licença do pack e
validar o acesso pelo fluxo autenticado já existente.

Para o Orca Mix-33G, a inspeção de header registrada no histórico encontrou
912 tensores, 40 camadas alvo + `blk.40` MTP e experts Q4_K/Q5_K/IQ4_XS; os
gate/up correspondem ao formato aceito pelo packer Strata. Isso sustenta
compatibilidade de formato, não o carregamento completo. O GGUF fonte segue
fixado por hash em [RUNTIME_MEMORY.md](RUNTIME_MEMORY.md). O W4A16 privado
`compressed-tensors` não é um input GGUF diretamente intercambiável nesses
engines; só usar uma derivação autorizada do Orca e identificar seu hash.

## Build Basalt-Ada e gates de elegibilidade

O preflight em b27b19 confirmou L4 de 23.034 MiB, driver 580.82.07, CUDA 13.0.88,
GCC 13.3, CMake 3.31.10, GLIBC 2.39 e 178 GiB livres em `/`. Com vLLM carregado,
havia 1,9 GiB de RAM disponível e zero swap. A compilação começou após a conclusão
dos streams e a parada do processo vLLM. A alocação e os caches foram preservados.

```bash
git clone --filter=blob:none https://github.com/KurrynDev13/Basalt-Ada.git /content/basalt-ada
git -C /content/basalt-ada checkout b79df2a0ecbb5140dec2b426f148a41e443b9c69
cmake -S /content/basalt-ada -B /content/basalt-ada/build-sm89 -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBASALT_MODELS=qwen4exp
cmake --build /content/basalt-ada/build-sm89 --target basalt -j2
```

Clone, compilação e empacotamento ocorreram em `/content` da VM. O binário tem
186.760.696 bytes e SHA-256
`c338b52e3ab2a2f43d5879d6478575e444be316e0cf16ae0d43fd4dabee4fb74`.
`cuobjdump` listou 103 cubins SM89 e `basalt --gpu-plan --gpu 0` identificou a L4.
Um kernel CUDA independente, compilado para SM89, retornou o marcador esperado
`0x89bada7a` na GPU. A versão embutida do executável é 0.5.7. O identificador
reprodutível é o commit acima, pois a CLI rejeita `--version`.

O [recibo do pacote](evidence/basalt-ada-sm89-build-2026-12-09.json) registra o
tarball v3 de 508.170.060 bytes guardado na VM e a pré-release pública de
101.757.000 bytes. A pré-release leva o mesmo executável, o código fixado do
servidor e do conversor, o launcher e as licenças. As bibliotecas CUDA 13 vêm
da VM. No Colab, o launcher usa o driver compatível do host em
`/usr/local/cuda-13.0/compat` quando disponível. Defina `CUDA_HOME` se o toolkit
estiver em outro diretório. O download público dispensa montar o Drive.
[Pré-release do Basalt-Ada SM89](https://github.com/aleffita/collabosm/releases/tag/runtime-basalt-ada-b79df2a-sm89).

```bash
set -euo pipefail
cd /content
sha=b47952336ce6ad7ba0821061cc09775a8dd561cb249f62516151744dff1d93b9
archive=basalt-ada-b79df2a-linux-x86_64-sm89.tar.gz
curl -fL -o "$archive" "https://github.com/aleffita/collabosm/releases/download/runtime-basalt-ada-b79df2a-sm89/$archive"
test "$(stat -c %s "$archive")" = 101757000
printf '%s  %s\n' "$sha" "$archive" | sha256sum -c -
install_dir=$(mktemp -d /content/basalt-install.XXXXXXXX)
tar -xzf "$archive" -C "$install_dir"
"$install_dir/basalt-ada-b79df2a-linux-x86_64-sm89/run-basalt.sh" --help
```

## Inferência do Mix-33G na L4

O GGUF original, com 33.102.024.960 bytes, foi verificado antes da conversão. O
conversor do mesmo commit rodou com `--compat-bf16 --no-vision`. A adaptação
converte os tensores hC em Q8_0 para BF16. A normalização Qwen4Exp exclui o bloco
MTP final deste derivado textual. A verificação reportou 1.022 tensores checados,
zero divergências e 12 seções com checksum válido. O
[recibo do ensaio](evidence/qwen4-l4-basalt-ada-2026-12-09.json) identifica os
hashes do GGUF e do pacote derivado.

Com janela de 32.768, `--ple-io ram`, uma requisição ativa e drafting desligado,
três streams de 256 tokens concluíram. A entrada contava 433 tokens antes da
formatação de chat e 455 tokens em `usage`. A mediana interna foi de **57,0 tok/s
de decode** e **0,40 s de TTFT**. O cliente mediu **4,896 s** de tempo total
mediano. O início do texto visível ocorreu após o primeiro token medido pelo
engine. A taxa de decode usa `/metrics` do runtime e a latência de ponta a
ponta usa o cliente. Esse ensaio usa janela e formato de pesos
diferentes do recibo vLLM de 1M.

O tensor Engram `per_layer_token_embd.weight` tem 10,73 GiB em IQ4_NL. O
`smaps` mostrou 11.250.304 KiB residentes no mapeamento do pacote após o load,
correspondentes ao tamanho da tabela. O runtime tocou suas páginas quando
`mlock` excedeu o limite do processo. As páginas ficaram residentes na amostra
e sujeitas a eviction. A L4 registrou 20.274 MiB usados de 23.034 MiB.

### Janela de 1M

Com `--max-context 1048576 --kv int8 --kv-resident 20480 --ple-io ram` e
um slot, o loader reportou 10,31 GiB de KV em RAM pinada além do Engram. O
primeiro ensaio processou 1.048.550 tokens inéditos e esgotou o limite de 10
tokens durante o raciocínio, antes de emitir texto. O ensaio seguinte usou
`reasoning_effort=none`, orçamento de raciocínio 0 e até 128 tokens de saída.
A API aceitou **1.048.423 tokens de entrada** e recuperou o marcador literal
colocado antes do preenchimento, com nove tokens de saída, **482,03 s** até o
primeiro texto e **482,24 s** de ponta a ponta. O runtime reportou zero prefixo
reutilizado e 37,2 tok/s de decode. Uma solicitação curta subsequente, na mesma
instância com janela de 1M, gerou 256 tokens a **50,8 tok/s**.

O carregamento tocou toda a tabela Engram em RAM. Após o ensaio longo, a leitura
de `smaps` encontrou **2.852.140 KiB** residentes no mapeamento do pacote, abaixo
dos 10,73 GiB da tabela, com `Locked=0`. Assim, a retenção integral do Engram em
RAM continua pendente para o perfil Basalt-Ada de 1M.

No primeiro ensaio de oito slots, o cache padrão de 10.240 experts ocupou o
orçamento de VRAM. O engine reduziu o plano a um slot e depois interrompeu o
carregamento do head com um erro CUDA. A configuração de um slot acima passou
após reaplicar o runtime na mesma alocação do Colab. Em novas tentativas de
oito slots, as configurações `--expert-cache 4` e `--expert-cache 2`, ambas
com reserva de 128 MiB, voltaram a planejar um slot. A primeira falhou no
upload do head. Na segunda, o recibo capturou a redução do planner e a
verificação posterior encontrou a porta fechada e a GPU livre. O vLLM
HiSparse segue como perfil validado para subir de uma a 32 requisições na
mesma L4.

Elegibilidade de cada candidato exige: (1) carregar o hash exato do Mix-33G ou
receita derivada aprovada, sem trocar pesos silenciosamente; (2) recuperar um
marcador em prompt real de ~1.048.550 tokens e registrar tokens/latência; (3)
confirmar PLE/Engram na residência escolhida e RAM/VRAM de pico; (4) testar uma
imagem, tool round-trip e reasoning via API; (5) medir MTP e DFlash2 em ensaios
separados, com taxa de aceitação; (6) repetir a comparação curta 1 → 8 → 32 → 1
com slots e pool explicitados. 32 históricos simultâneos de 1M não são
inferidos de um pool de 1M. Preservar o vLLM como controle; nenhuma publicação
foi feita. Publicação fica restrita ao HF privado depois de todos os gates.

## Basalt-Ada com DFlash2, visão e pool elástico na L4

O pack derivado do Orca Mix-33G recebeu `mmproj-BF16.gguf` e DFlash2
fixados em revisão e SHA-256. A operação reaproveitou os tensores do pack
original e ocorreu na mesma VM da referência vLLM. Use o
[recibo do ensaio](evidence/qwen4-l4-basalt-dflash2-2026-12-10.json)
para identificar o artefato e a carga.

O Basalt abriu quatro slots com janela anunciada de 820.000 tokens usando
KV `k8v4` e pool elástico. Essa combinação omite `--kv-resident`, que faz
cada slot reservar seu próprio KV nessa revisão. Na rajada do runner
`colab-qwen`, os dois runtimes completaram 8/8 pedidos com quatro clientes.
Basalt entregou **36,8 tok/s agregados** e **20,5 tok/s por conversa** na
mediana. O vLLM entregou **19,6** e **9,9 tok/s**, respectivamente. O TTFT
p95 ficou em **11,53 s** no Basalt e **22,22 s** no vLLM. As representações
dos pesos e os números de tokens efetivos diferem. Com um cliente, os dois
turnos do Basalt fizeram 89,6 e 78,0 tok/s de decode interno. O tempo de
ponta a ponta dessa rodada inclui a reinicialização automática do engine.

O encoder dinâmico do pin anunciou visão, mas o primeiro pedido falhou
porque o M-RoPE tinha só a faixa identidade. Uma adaptação da alocação do
upstream reserva uma faixa adicional por slot de imagem. A build SM89 com
essa mudança identificou duas imagens no mesmo turno em 0,408 s. Um turno
seguinte com uma imagem no histórico e outra nova terminou em HTTP 503
por erro CUDA. A disponibilidade de visão exige esse teste entre turnos.
[Alocação do M-RoPE no upstream](https://github.com/jesdga95/basalt/blob/c696074aa19b348df8efcdf2ce5da31f3a61293e/src/models/qwen4exp/load/weights.cpp#L188) ·
[Adaptação compilada para SM89](evidence/basalt-ada-mrope-ranges-2026-12-10.patch).

O encoder CPU confirmou o mesmo erro com DFlash2. Com a especulação
desativada no encoder dinâmico, os três pedidos passaram, incluindo oito
imagens históricas e uma nova. Esse controle fez **52,4 tok/s por conversa**
em C1 e, em C4, **11,3 tok/s por conversa** e **26,4 tok/s agregados**.
Na taxa observada de 2,73 CU/h, as rajadas C4 custaram aproximadamente
**20,61 CU por milhão** no Basalt DFlash2, **28,72** no Basalt sem
especulação e **38,69** no vLLM. O cálculo usa a vazão agregada de ponta
a ponta da rajada, incluindo prefill.

No mesmo processo com quatro slots e especulação desativada, um pedido
solo preencheu **779.990 tokens** de entrada, com zero cache reutilizado,
e recuperou o marcador. O cliente mediu **363,87 s de TTFT**. O engine
mediu **2.146 tok/s no prefill** e **34,4 tok/s** nos dez tokens de saída.
O ensaio confirma um pedido longo em um pool de quatro slots.

Com `--short-read 0`, o DFlash2 continuou ligado e os três casos visuais
passaram. A mudança força o caminho de prefill também para os trechos
curtos do pedido. Três rajadas mistas de quatro clientes passaram nos
12 marcadores. Uma resposta deixou uma tag de raciocínio aparecer no
texto, e o engine registrou avisos CUDA em algumas leituras visuais.

No replay aquecido do `colab-qwen`, esse perfil mediu **91,1 tok/s** de
decode solo e **28,7 tok/s agregados de ponta a ponta**. Em quatro clientes,
mediu **16,7 tok/s por conversa** na mediana e **35,1 tok/s agregados**.
O TTFT mediano solo ficou em **2,90 s**. No vLLM com a mesma carga, ficou
em **5,62 s**. O cache teve 41% de acertos no recibo do Basalt. A validação
de 779.990 tokens acima usou o controle sem especulação.

O mesmo runner de qualidade do vLLM mediu **3/4 no AIME 2025** e
**12/12 no HumanEval** com DFlash2 e `--short-read 0`. O AIME demorou
59 s na fase de avaliação e uma questão atingiu o teto de geração.
Na rodada seguinte, o primeiro pedido curto de calibração encerrou
o engine em `gdn_commit_lazy` antes de iniciar o contexto longo.

O Engram IQ4_NL ocupa 11.520.258.048 bytes. Nesta build, `mincore` mediu sua faixa
exata no pack em 100% durante o load, 6,43% no fim do load inicial e 92,44%
após releitura no ensaio seguinte. O limite de `mlock` da VM é 8 MiB. A
opção `--ple-io ram` aqueceu o mapeamento. No ensaio longo, a releitura
após o load deixou 93,76% das páginas residentes antes do prefill e
92,35% depois. A build abaixo repete a medição dentro do processo do engine.

O MiniMax M4 publica um caminho para buscar KV frio do SSD com
antecedência de duas camadas de atenção. A implementação NVIDIA do
MFlashKV usa RoCEv2 e DOCA GPUNetIO e o alvo assume controle de um NVMe
dedicado. O caminho disponível na L4 usa o pool de KV do runtime e a RAM
da VM. Use a arquitetura publicada como referência para medir a retenção
de históricos e o custo de mover páginas entre tiers.
[MFlashKV e MSA2](https://www.minimax.io/blog/mflashkv-open) ·
[Requisitos do MFlashKV](https://github.com/MiniMax-AI/MFlashKV/blob/main/README.md).

### Engram residente e commit imediato do GDN

Uma segunda build SM89 manteve o backport de M-RoPE e `--short-read 0`,
desativou o commit adiado do estado GDN e registrou a faixa do Engram com
`cudaHostRegister`. Os demais caminhos assíncronos conservaram a seleção
da revisão original. O patch experimental registra páginas de um
mapeamento privado somente para leitura e desfaz o registro antes do
`munmap`. [Patch compilado](evidence/basalt-ada-gdn-ple-2026-12-10.patch) ·
[API CUDA de registro de memória](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html).

Durante os testes de qualidade e durante o prefill longo, o `pagemap`
do processo do engine indicou **2.812.563 de 2.812.563 páginas presentes**,
zero páginas em swap e zero páginas compartilhadas na faixa registrada
de 11.520.258.048 bytes. A medição em outro processo, sobre o arquivo,
mostrou que quase todo o cache do arquivo já havia sido recuperado pelo
SO. A evidência de RAM do Engram vem do mapeamento privado do engine.

As mesmas amostras publicadas em [Avaliação do Qwen4](QWEN4_EVALUATION.md)
passaram em **4/4 no AIME 2025** e **12/12 no HumanEval**. Os três casos
visuais e 12 marcadores em três rajadas mistas de quatro clientes também
passaram. Um pedido de texto incluiu a tag `</think>` no conteúdo e
houve avisos CUDA durante leituras visuais. A série anterior com a mesma
quantização e commit adiado fez 3/4 e 12/12. A amostra AIME tem quatro
questões e serve como regressão de perfil, com semente e teto fixos.

Com DFlash2 ativo, o mesmo pedido frio recuperou o marcador em **779.990
tokens reais**, com **364,55 s de TTFT** e prefill de **2.142 tok/s**. As
páginas do Engram continuaram presentes ao fim. Um segundo pedido de 33
tokens chegou cerca de um minuto depois do início do prefill. Ele acertou
seu marcador, com **301,68 s de TTFT**. Os quatro slots atendem rajadas
curtas com isolamento, mas esse prefill frio ainda retém as outras
conversas. Nesse pin, o adapter Qwen4 declara zero linhas para as janelas
de prefill e mantém o yield desativado. `--prefill` dimensiona o trabalho
de leitura e preserva a admissão exclusiva. O upstream passou a intercalar
decode de slots ativos com chunks de 8.192 posições em leituras acima de
16K. A correção ainda deixa novas admissões na fila. São dois testes
distintos para o próximo backport: a maior pausa entre tokens de um stream
já ativo e o TTFT de um novo pedido curto que chega durante o prefill.
[Adapter no pin SM89](https://github.com/KurrynDev13/Basalt-Ada/blob/b79df2a0ecbb5140dec2b426f148a41e443b9c69/src/models/qwen4exp/serve/qfn_session.hpp#L14-L19) ·
[Correção upstream #1962](https://github.com/jesdga95/basalt/pull/1962) ·
[Sondagem de concorrência e residência](evidence/qwen4-l4-basalt-eager-ple-2026-12-10.json).

O backport direto de #1962 retornou nove conflitos de arquivos em
`git apply --check` no pin. Mesmo com os conflitos resolvidos, a geometria
testada entra no caminho `turns` porque o pin declara que `k8v4` carece de
kernels de atenção batelada. O guard do upstream pede slots batelados,
uma GPU, sem divisão por camadas ou peer. Dimensione primeiro um formato
aceito, como `int8`, para verificar se o pool ainda pode acomodar mais de
720 mil tokens. O yield de admissão usa `BYIELD` e exige que o adapter
preserve o estado no limite de chunk. A correção genérica de `BYIELD 0`
continua dependendo desse suporte do Qwen4.
[Compatibilidade KV no pin](https://github.com/KurrynDev13/Basalt-Ada/blob/b79df2a0ecbb5140dec2b426f148a41e443b9c69/src/models/qwen4exp/cli/kv_batch.hpp#L7-L18) ·
[Seleção de `turns`](https://github.com/KurrynDev13/Basalt-Ada/blob/b79df2a0ecbb5140dec2b426f148a41e443b9c69/src/models/qwen4exp/serve/verify.cpp#L182) ·
[Yield genérico upstream #1860](https://github.com/jesdga95/basalt/pull/1860).

A revisão Ada `06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca`, posterior ao
binário usado nas medições, rebasa o fork sobre o upstream 0.7.2+ e aceita
SM89 no CMake. O adapter reconhece `k8v5` no caminho batelado e oferece
janelas de 8.192 linhas quando os slots usam lotes numa só GPU. O formato
do pack continua na versão 2. A próxima execução pode verificar o mesmo
pack Orca com uma build separada dessa revisão e `--kv k8v5 --kv-pool`.
O log deve confirmar que o pool cabe e que o scheduler entrou no caminho
batelado. O caminho genérico de `BYIELD` pode estacionar texto no fim
de um chunk já confirmado e retomar o mesmo slot após admitir um pedido
curto. Esse caminho exige cache de prompt e um grid elegível. Qwen4
ainda herda `prefill_yieldable() = false`, que desativa a interrupção
dentro do chunk e o anúncio de yield multimodal. Meça a maior pausa
de um stream já em decode e o TTFT de um pedido novo de 33 tokens
como controles distintos. O pin anterior registrou 364,55 s para o
prefill e 301,68 s para o novo pedido.
[Alvo SM89](https://github.com/KurrynDev13/Basalt-Ada/blob/06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca/cmake/target_arch.cmake) ·
[Janelas do Qwen4](https://github.com/KurrynDev13/Basalt-Ada/blob/06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca/src/models/qwen4exp/serve/qfn_session.cpp#L550) ·
[Yield após o chunk](https://github.com/KurrynDev13/Basalt-Ada/blob/06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca/src/program/serve/session_engine.cpp#L2204) ·
[K8V5 em lotes](https://github.com/jesdga95/basalt/pull/1347).

Um ensaio comunitário na RTX 4060 Ti SM89 comparou `int8` e `k8v4`
no mesmo pack com 32.680 tokens. `int8` teve prefill de 3.154 tok/s e
decode de 49,4 tok/s. `k8v4` teve prefill de 2.791 tok/s e decode de
58,6 tok/s. O laboratório também demonstrou recuperação de estado de 512K
via SSD, com 17,54 s totais na repetição e 233,89 s a frio. Os dados usam
outro checkpoint quantizado, especulação desligada, Windows e outro
processador. Motivam medir `int8` e retomada no Orca com o mesmo harness
e deixam em aberto o custo da movimentação de KV na L4.
[Benchmark de referência SM89](https://github.com/zefstones/gpu-inference-lab/blob/ef1984433b56b0893a63ecbfa6f827c9ea97ecc8/BENCHMARKS.md).

| Perfil na mesma L4 | Decode C1 mediano | TTFT C1 mediano | Vazão C4 | TTFT C4 p95 | CU por milhão C4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM W4A16 | 38,10 tok/s | 5,62 s | 19,65 tok/s | 22,22 s | 38,59 |
| Basalt Orca com DFlash2 e commit adiado | 91,12 tok/s | 2,90 s | 35,11 tok/s | 11,56 s | 21,60 |
| Basalt Orca com DFlash2, commit imediato e Engram registrado | 70,72 tok/s | 2,78 s | 33,84 tok/s | 13,49 s | 22,41 |

As três linhas reaplicam a mesma rajada `colab-qwen`. Cada linha tem dois
pedidos solo e oito em C4, com representações de pesos e contagens de saída
diferentes entre runtimes. A vazão agregada inclui prefill. As duas builds
Basalt usam a mesma quantização e a mesma janela. A aceitação de DFlash2
solo mudou de 61,09% para 43,32%. Essa amostra mede o custo do perfil
combinado. Para atribuir o delta ao commit GDN ou ao registro das páginas,
é preciso variar uma opção por vez com cache e sequência de pedidos fixos.

Dois pedidos SSE diretos a `/v1/responses` emitiram `response.completed`.
Um reconheceu duas imagens e o outro emitiu os eventos de argumentos da
ferramenta e retornou o argumento esperado. A promoção ao gateway também
requer alias, capabilities, autenticação e execução pelo Harness. O vLLM
gerenciado é o perfil servido enquanto o candidato avança nesses gates.

### Basalt-Ada `06fd7ec` com K8V5

A build SM89 carregou o mesmo pack Orca da revisão anterior, com
`--max-context 820000 --max-running 4 --kv k8v5 --kv-pool`, DFlash2
com janela oito, visão dinâmica e Engram em RAM. O log confirmou a
captura dos grafos de decode batelado e estimou capacidade inicial de
1.560.352 células KV compartilhadas. As quatro vagas podem dividir
esse pool. Quatro contextos cheios exigiriam 3.280.000 células.

Com o modelo carregado, a rajada 1 → 4 → 1 passou com **12/12 pedidos
isolados**. O decode solo foi **95,75 e 90,21 tok/s** com TTFT de
**2,53 e 2,52 s**. Em C4, a vazão foi **46,19 tok/s agregados**, o
TTFT p95 **10,10 s** e o custo **16,42 CU por milhão de tokens de
saída**, à taxa observada de 2,73 CU/h. A revisão K8V4 com GDN imediato
registrou 70,72 tok/s solo, 33,84 tok/s agregados em C4, p95 de 13,49 s
e 22,41 CU por milhão. A repetição usou outro salt no gerador de
prefixos. A primeira passagem usou o mesmo salt da referência e fez
49,0 tok/s em C4, depois de um pedido inicial que incluiu o carregamento
e levou 102,92 s até o primeiro texto.

O loader registrou 10,73 GiB de Engram em RAM anônima, com páginas
grandes transparentes presas pelo driver CUDA. Durante o prefill longo,
a região principal da tabela ocupava 11.249.664 KiB de RSS e o
processo tinha zero swap. Essa revisão usa `RamTable`, então o antigo
teste de residência por offset do arquivo deu lugar à leitura do RSS da
região anônima do processo.

O mesmo prompt frio de **779.990 tokens** recuperou o marcador em
**325,71 s**. O K8V4 levou 364,55 s com o mesmo corpo. A repetição
exata reutilizou **779.985 tokens** e entregou texto em **3,21 s**.
Um pedido de 36 tokens submetido após 63 s de prefill aguardou
**263,16 s** pelo primeiro texto, até o fim da leitura longa. Em outro
ensaio, um pedido que já gerava tokens teve uma pausa máxima de
**2,90 s** entre eventos de conteúdo durante a leitura concorrente de
100.040 tokens. Ambos recuperaram seus marcadores.
O resultado preserva o ganho do scheduler para streams já ativos e
expõe a fila de admissão quando o prefill começa sozinho.

A build nova repetiu **4/4 no AIME 2025**, **12/12 no HumanEval** e
recuperou as três cores em uma conversa com oito imagens no histórico
e uma no novo turno. A questão AIME de índice 1 terminou em 3.929
tokens, dentro do teto de 4.096. O recibo registra os IDs para
comparação antes de trocar o runtime do gateway.
[Recibo K8V5](evidence/qwen4-l4-basalt-k8v5-2026-12-10.json) ·
[Recibo K8V4](evidence/qwen4-l4-basalt-eager-ple-2026-12-10.json) ·
[Loader RamTable](https://github.com/KurrynDev13/Basalt-Ada/blob/06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca/src/core/ram_table.cpp).

### Admissão de pedidos durante um prefill iniciado sozinho

No pin K8V5, o Qwen4 já usava janelas de 8.192 posições quando outro
slot estava em decode. Na admissão isolada, a grade do adapter tinha
zero linhas. Assim, `BYIELD` ficava sem um limite de chunk para
estacionar a leitura. O patch reaproveita a grade existente para
admissões elegíveis do Qwen4. A condição de batching e o checkpoint
parcial continuam no scheduler upstream.

Na mesma L4, com as mesmas entradas, o servidor cedeu o slot no token
**188.416**. O pedido curto de 36 tokens começou a emitir em **6,11 s**,
frente a **263,16 s** sem o patch, e terminou enquanto a leitura longa
continuava. O prompt de **779.990 tokens** retomou o prefill e recuperou
o marcador em **315,79 s**, frente a 325,71 s no controle. A repetição
chegou a **3,03 s** com 779.985 tokens reutilizados. No ensaio de um
stream já em decode, a maior pausa ficou em **2,87 s**, frente a 2,90 s.

Com o mesmo salt da linha K8V5 de controle, os dois trechos solo
mantiveram **93,14 e 92,45 tok/s** e os **12/12 pedidos** passaram
pelos canários de isolamento. Em C4 o decode mediano por conversa
passou de 36,25 para **28,15 tok/s**, a vazão agregada de 46,19 para
**47,39 tok/s** e o TTFT p95 de 10,10 para **11,04 s**. O custo da
rajada ficou em **16,00 CU por milhão de tokens gerados** à mesma taxa
da L4. Cada trecho C4 tem oito pedidos. As contagens de saída por
pedido variam mesmo com temperatura zero.

Os mesmos IDs passaram **4/4 no AIME** e **12/12 no HumanEval**. A
questão AIME de índice 1 usou 4.088 dos 4.096 tokens disponíveis.
A conversa com oito imagens anteriores e uma imagem nova retornou
as três cores esperadas. A execução em API direta mede o runtime.
O teste via gateway e Harness continua como critério de promoção.

O arquivo de **62.230.669 bytes** foi criado na VM, com o binário SM89,
código do servidor, ferramentas, licenças e recibo da build. O
executável tem 124 cubins SM89. Uma extração independente serviu o pack
existente com alias `Qwen4`. A saúde retornou 503 durante o carregamento
e 200 ao terminar. A consulta sem chave recebeu 401. Chat Completions
autenticado devolveu o marcador e Responses em SSE emitiu
`response.completed` com o texto esperado.
O Colab baixou a pré-release pública e validou o SHA-256 do arquivo.
O pack de pesos foi enviado diretamente da VM ao Hugging Face privado.
A revisão `159226e3013b97f8d253ed12e81953cfa95db83a` confirmou tamanho
e SHA-256 idênticos aos da execução. A versão fixada do DFlash2 é
`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`.
[Recibo do patch](evidence/qwen4-l4-basalt-lone-prefill-2026-12-10.json) ·
[Patch reproduzível](evidence/basalt-ada-lone-prefill-2026-12-10.patch) ·
[Pré-release SM89](https://github.com/aleffita/collabosm/releases/tag/runtime-basalt-ada-06fd7ec-sm89-grid) ·
[Admissão por limite de chunk upstream](https://github.com/jesdga95/basalt/pull/1860).

### Perfil gerenciado no Control Plane

No wizard, **Qwen4-35B-A3B Orca · Basalt-Ada** seleciona o pack privado
fixado para a L4. O instalador confere o arquivo e reaproveita a cópia
validada por recibo. O perfil usa janela de 820.000 tokens, Engram em
RAM, visão dinâmica, DFlash2 e quatro vagas no pool KV compartilhado.
A troca do vLLM para o Basalt passou pelo Control API na mesma VM.

O supervisor acompanhou o PID registrado pelo launcher durante o
carregamento. Após saúde 200, o gateway respondeu em `/models` e
`/v1/models` com `Qwen4`, visão, a janela efetiva e `Off`, `Low`,
`High` e `Xhigh`. A chamada com oito imagens no histórico e uma nova
retornou as três cores em 2,22 s até o primeiro texto. O DeepSeek
Harness abriu o modelo via ACP, selecionou `Low` e completou uma
resposta pelo endpoint local de Responses.

A mesma rajada `colab-qwen` no endereço local alternou **1 → 4 → 1**
com **12/12 pedidos isolados**. Os dois trechos solo tiveram **92,97 e
93,64 tok/s** de decode mediano e primeiro texto em **2,69 e 2,66 s**.
Em C4, a vazão agregada foi **46,87 tok/s**, o decode mediano por
conversa **37,05 tok/s** e o TTFT p95 **10,31 s**. As séries diretas e
via gateway geraram contagens diferentes de saída, registradas no recibo.
[Recibo do gateway](evidence/qwen4-l4-basalt-lone-prefill-2026-12-10.json).

### Reuso do prefixo de ferramentas pelo gateway

O fixture de 16 funções do ensaio vLLM também serviu para testar o
gateway Basalt. Com `tool_choice=none`, o encoder imprime o prompt
sem catálogo e relata 1.223 tokens. Com `auto`, o catálogo entra no
prompt e a primeira leitura leva **5,42 s** para 14.167 tokens. Antes
da correção, mudar só a ordem das chaves do schema zerava o cache e
levava **5,32 s** até o primeiro texto.

O gateway local passou a ordenar as chaves dos objetos de cada
função no Basalt. A ordem da lista de ferramentas, dos arrays do
schema e das mensagens segue a requisição. Na repetição pela mesma VM,
as três variantes de catálogo reaproveitaram **13.982 de 14.007 tokens**.
O turno com chaves reordenadas chegou a **0,93 s**. Os seis pedidos
terminaram com dois tokens de saída. O canário de chamada forçada
retornou o mesmo nome de função e argumentos nas duas serializações.
[Recibo dos seis pedidos](evidence/qwen4-l4-basalt-lone-prefill-2026-12-10.json) ·
[Fixture reaproveitado](../scripts/probe_qwen4_tool_prefix.py).

### Ferramentas e histórico visual no mesmo prefixo

O Qwen4, consultado em inglês pelo DeepSeek Harness, sugeriu aquecer o
catálogo antes de uma rajada multimodal. O canário juntou os mesmos 16
schemas a oito imagens anteriores e uma nova. Em texto livre, três de
cinco pedidos listaram as cores na ordem esperada. Duas repetições dos
sufixos problemáticos chegaram ao teto de saída. Um novo prefixo com
o catálogo ativo respondeu com as três cores.

Com um schema JSON para identificar `A`, `B` e `C`, os **cinco pedidos**
devolveram as cores corretas e terminaram normalmente. O pedido frio de
**14.640 tokens** levou **5,77 s** ao primeiro texto. Quatro pedidos
simultâneos reaproveitaram **14.612 tokens** cada e começaram a responder
em **0,98–1,77 s**. O grupo quente compartilhou o catálogo e o histórico
do pedido inicial. A amostra verifica reuso e qualidade desse canário.
[Recibo do histórico misto](evidence/qwen4-l4-basalt-lone-prefill-2026-12-10.json).

### Janela cheia no perfil gerenciado

A mesma L4 reaproveitou a build SM89 e o pack verificados. O Control Plane
mudou somente `BASALT_CONTEXT` para **1.048.576**, com as quatro vagas,
K8V5, Engram em RAM, visão e DFlash2. Os dois endpoints de modelos
reportaram a janela efetiva, alias `Qwen4` e os quatro níveis de esforço.
O canário com oito imagens no histórico e uma nova recuperou as três
cores, com **1,62 s** até o primeiro texto.

O [probe existente](../scripts/probe_long_context.py) usou 58.248 linhas,
recuperou o marcador em **1.048.514 tokens de entrada** e gerou dez
tokens. A repetição exata reaproveitou **1.048.509 tokens**. O pedido de
36 tokens chegou 63 s após o início da leitura fria. O engine cedeu no
token 188.416, atendeu o pedido curto e retomou a leitura longa.

| Leitura do mesmo tipo de fixture | Basalt 820K | Basalt 1M |
| --- | ---: | ---: |
| Entrada efetiva | 779.990 | 1.048.514 |
| TTFT frio | 315,79 s | 461,90 s |
| TTFT da repetição exata | 3,03 s | 3,46 s |
| TTFT do pedido curto durante a leitura | 6,11 s | 7,30 s |

O controle longo foi medido no runtime direto. A janela de 1M foi
medida pelo gateway local. O fixture foi ampliado e o pedido curto
permaneceu idêntico. Durante e após a leitura, a região anônima da
tabela Engram manteve **11.249.664 KiB de RSS**, com zero swap no
processo. O pool estimou **1.551.616 células** compartilhadas ao iniciar.
Quatro conversas com a janela cheia exigiriam 4.194.304 células.

Na rajada publicada de dois turnos por agente, as duas janelas usaram o
gateway, o mesmo salt e a sequência **1 → 4 → 1**. Os **12 pedidos**
preservaram seus marcadores em cada perfil. A série de 1M começou
logo após a repetição do contexto cheio. Durante a rajada, o runtime
encolheu o backing KV longo de 1.048.576 para 8.192 células e retomou
espaço para o cache de experts. As trajetórias geraram volumes
diferentes de saída.

| Rajada gerenciada | Basalt 820K | Basalt 1M após a leitura longa |
| --- | ---: | ---: |
| Decode mediano, primeiro C1 | 92,97 tok/s | 69,4 tok/s |
| Decode mediano, retorno a C1 | 93,64 tok/s | 83,2 tok/s |
| Vazão agregada em C4 | 46,87 tok/s | 43,90 tok/s |
| TTFT p95 em C4 | 10,31 s | 12,01 s |
| CU por milhão de tokens de saída em C4 | 16,18 | 17,27 |

Os mesmos IDs de qualidade passaram **12/12 no HumanEval** e
**3/4 no AIME** a 1M, frente a 12/12 e 4/4 no controle. A questão de
ID 1 atingiu o teto de 4.096 tokens na rajada. Em execução isolada,
o avaliador marcou a questão como correta a 4.096, ainda truncada,
e a 6.144, com término normal após 5.625 tokens. Os retestes mantêm
o resultado original da bateria e registram a sensibilidade ao teto.

A configuração de catálogo de 820K permanece como padrão. A janela
de 1M fica selecionável no wizard e pode ser aplicada na mesma VM.
Para medir o efeito da janela na vazão curta, compare antes e depois de
uma leitura longa em cada perfil. Registre o backing KV, o número de
experts em VRAM e os tokens aceitos pelo drafter a cada rodada.
[Recibo de 1M](evidence/qwen4-l4-basalt-managed-1m-2026-12-10.json) ·
[Controle de 820K](evidence/qwen4-l4-basalt-lone-prefill-2026-12-10.json).

### Retomada de conversas com o cache em disco

Em uma nova rajada no perfil de 1M, o decode solo chegou a **86,49 e
86,53 tok/s** depois que o KV longo cedeu espaço aos experts. Os
12 pedidos passaram com isolamento. O primeiro texto solo chegou em
2,56 e 2,65 s e a vazão agregada com quatro clientes ficou em
43,74 tok/s. A configuração era a mesma da rajada anterior. O estado
inicial do cache, o volume de saída e a aceitação do DFlash2 variaram.

O wizard expõe a cota do cache em disco em MiB. Zero é o padrão.
O runtime guarda snapshots do KV no diretório privado do modelo na
própria VM e pode lê-los após reutilizar os slots. Ao voltar a zero,
os snapshots existentes ficam na VM e a nova execução usa o cache
em memória. O engine aplica seus limites de RAM e espaço ao escolher
quando gravar. [Implementação fixada da gravação](https://github.com/KurrynDev13/Basalt-Ada/blob/06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca/src/program/serve/session_engine.cpp#L669) ·
[Investigação upstream de snapshots grandes](https://github.com/jesdga95/basalt/issues/1377).

Na mesma L4, o ensaio de **20.480 MiB** repetiu o corpo de 1.048.514
tokens, o pedido curto sobreposto e a carga `colab-qwen` do controle.
Depois da primeira leitura, a fila de gravação padrão de 4.096 MiB
recusou o snapshot de 10.622 MiB. Sob demanda dos outros slots, o
engine moveu a conversa para RAM em 7,82 s. A retomada devolveu o
marcador com 1.048.513 tokens em cache. Depois dela, o engine gravou
a conversa em disco por streaming em 30,91 s e conservou o arquivo
quando o runtime foi recarregado. O adaptador aplica a mesma cota
configurada ao armazenamento e à fila, com a admissão de RAM feita
pelo Basalt.

| Mesmo pedido de 1.048.514 tokens de entrada | Tokens reaproveitados | TTFT |
| --- | ---: | ---: |
| Leitura fria | 0 | 464,67 s |
| Repetição com KV em VRAM | 1.048.509 | 3,94 s |
| Retomada da RAM depois da rajada | 1.048.513 | 6,83 s |
| Retomada do disco depois de recarregar o runtime | 1.048.513 | 37,79 s |

Na última linha, o engine mediu **30,80 s** para ler 11,28 GB do disco
e **2,45 s** para remontar o estado no dispositivo. O marcador
continuou correto. A região Engram manteve **11.249.664 KiB de RSS**
e o processo registrou zero swap.

Após recarregar, o perfil acertou **4/4 no AIME** e **12/12 no
HumanEval** com os mesmos IDs e tetos da baseline. O avaliador marcou
correta a questão de ID 1, que atingiu 4.096 tokens. O canário visual
com oito imagens no histórico e uma nova recuperou as três cores.
Depois dessas chamadas, um novo turno na conversa longa chegou a
**1.048.540 tokens de entrada**. O engine restaurou 1.048.513 tokens
do disco, leu 27 novos e recuperou o marcador em **38,76 s** de TTFT.

As duas rajadas do ensaio passaram com **12/12 pedidos isolados**.
A fase C4 depois do prompt longo teve **29,37 tok/s** agregados e
**21,45 s** de TTFT p95, durante a movimentação do KV. A volta ao
decode solo alcançou **95,07 tok/s** medidos nessa rodada. A função
fica opcional para conservar contexto entre conversas e
recarregamentos, com latência de cópia explícita na comparação.
[Recibo da retomada](evidence/qwen4-l4-basalt-conversation-cache-2026-12-10.json).

### Latência de restauração e retenção de conversas na RAM

O Colab abriu os blocos `.bcs` com `O_DIRECT`. Uma leitura posicional
de 24 blocos por rodada comparou oito e dezesseis leitores em grupos
disjuntos de 1.038.483.456 bytes. As medianas de quatro rodadas por
condição ficaram em **362,37** e **363,50 MB/s**. Na primeira tentativa,
reler os mesmos blocos acelerou ambas as condições. O ensaio com
grupos disjuntos evitou usar esse aquecimento como ganho. O Basalt
fixado já lê em até oito threads com partes de 4 MiB e valida hashes
dos blocos lidos. [Caminho de leitura em Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada/blob/06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca/src/core/conversation_store.cpp#L530).

Durante uma nova restauração de 1.048.514 tokens, dois pedidos de
36 tokens enviados após 7 e 14 s tiveram **32,62** e **25,62 s** de
TTFT. O pedido longo entregou texto em **38,68 s** e os dois curtos
terminaram depois dele. A repetição dos dois pedidos curtos com
31 tokens reaproveitados levou **1,00** e **2,30 s**, respectivamente.
A fila continuou atendendo quatro vagas após o carregamento do
snapshot. A latência acima inclui a espera pelo I/O dentro do engine.

O ensaio seguinte repetiu a sequência já documentada. Restaurou a
conversa do disco, executou o canário visual, as quatro tarefas AIME
e as 12 HumanEval, e então abriu um novo turno de 1.048.540 tokens.
A política por valor do Basalt mantém na RAM os estados com maior
expectativa de economia de prefill por MiB.

| Cota adicional de RAM | Origem da retomada após as tarefas | TTFT | AIME | HumanEval |
| --- | --- | ---: | ---: | ---: |
| 0, controle | Disco | 38,76 s | 4/4 | 12/12 |
| 12.288 MiB | Disco | 37,69 s | 3/4 | 12/12 |
| 8.192 MiB | Disco | 37,40 s | 3/4 | 12/12 |

Com 12.288 MiB, o engine reteve 11.072.347.040 bytes de buffers
após restaurar a conversa. Na troca de slot, a admissão recusou
um snapshot de 10.761 MiB com 7.077 MiB disponíveis. A cota menor
deixou de reter aqueles buffers e o turno seguinte ainda usou o
snapshot do disco. As duas variantes recuperaram o mesmo marcador
e passaram no canário visual. A questão AIME de ID 1 atingiu o teto
com 12.288 MiB e terminou com uma resposta incorreta antes do teto
com 8.192 MiB. O ensaio preserva os resultados de cada amostra.

O perfil servido voltou à configuração de controle. O caminho
síncrono de leitura continua sendo a causa observada da espera dos
pedidos curtos durante a restauração. [Recibo de I/O e retenção](evidence/qwen4-l4-basalt-restore-io-2026-12-10.json).

### Restauração de KV diretamente dos arquivos

O controle e a variante rodaram na mesma L4, com o mesmo pack Orca,
contexto de 1.048.576, DFlash2, Engram em RAM, `k8v5` e quatro vagas
elásticas. As duas inicializações usaram em sequência uma cópia isolada do store, com o
mesmo marcador de 1.048.514 tokens de entrada. A variante selecionou o
caminho nativo de leitura pelos arquivos para imagens a partir de 8 GiB.

| Caminho | Leitura antes da restauração | Restauração ao slot | Soma |
| --- | ---: | ---: | ---: |
| Snapshot inteiro em RAM | 31,32 s | 2,44 s | 33,76 s |
| KV lido a partir dos arquivos | 0,69 s | 30,99 s | 31,68 s |

A variante materializou 0,21 GB de estado lógico na RAM e transferiu
11,07 GB de KV a partir dos arquivos. O pico de RSS do engine subiu
cerca de 149 MiB no ensaio e o swap permaneceu zerado. O marcador saiu
correto com 1.048.513 tokens reaproveitados e TTFT de **36,40 s**. Dois
pedidos curtos sobrepostos esperaram **30,50 s** e **23,50 s** e
terminaram depois da conversa longa. Quando repetidos com o engine
livre, levaram **1,00 s** e **2,29 s** de TTFT. Uma rodada mede a
diferença de 2,08 s nas fases nativas, com a transferência e a ordem de
chegada do tráfego registradas separadamente. O runtime servido usa o
artefato de controle. [Recibo e patch experimental](evidence/qwen4-l4-basalt-streamed-restore-2026-12-10.json).

O loop de admissão do Basalt já deixa um prefill longo ceder a vez a
pedidos curtos com `BYIELD`. A restauração do snapshot ocorre antes desse
ponto. O caminho que lê a partir dos arquivos mantém os hashes e a
validação do formato, mas chama a transferência para o slot no mesmo
fluxo de admissão. Intercalar janelas GPU nessa chamada exigiria isolar
o estado do drafter e tratar cancelamento e cópias incompletas antes de
reutilizar o slot. [Restauração no código fixado](https://github.com/KurrynDev13/Basalt-Ada/blob/06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca/src/program/serve/request_restore.cpp#L262).

O vLLM OffloadingConnector e o SGLang HiCache dão referências para uma
etapa assíncrona que prepara blocos verificados enquanto o escalonador
atende outras requisições. No MiniMax M4, o MFlashKV antecipa a seleção de
blocos em duas camadas com treinamento e usa essa antecedência para
ocultar o I/O. O ensaio com os pesos Orca atuais avalia a espera por
restaurar um prefixo do histórico, com a atenção do checkpoint intacta.
[vLLM KV Offloading](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/) · [SGLang HiCache](https://www.sglang.io/blog/hicache) · [Artigo MFlashKV](https://arxiv.org/abs/2612.09588).

### Preparação assíncrona de um snapshot em RAM

O protótipo adiciona `PLOAD` ao protocolo de prompts retidos do Basalt.
Um pedido de texto longo com match suficiente no disco pode iniciar uma
leitura validada na CPU. O servidor cede o controle enquanto aguarda a
leitura e repete o match de slots antes de retomar o pedido. Apenas o
thread de inferência restaura o estado para a GPU, depois de conferir
a identidade e o comprimento do snapshot. O worker tem buffers de leitura
próprios e o cancelamento é verificado entre blocos.

As duas primeiras medições com saída de 1M seguiram a rota síncrona. O
diagnóstico confirmou que o preloader procurava um snapshot com `cvec`
desligado, enquanto a requisição padrão usa `cvec=1`. A versão seguinte
usa o modo padrão na procura e conserva a rota existente para requisições
que desativam `cvec` ou contêm mídia. O código experimental está em
[patch separado](evidence/basalt-ada-async-restore-2026-12-10.patch), sobre
o mesmo pin com o [ajuste de prefill](evidence/basalt-ada-lone-prefill-2026-12-10.patch).

A L4 verificou **1.048.513 tokens** em segundo plano. A camada Python
comparava a linha inteira do protocolo, incluindo a quebra de linha,
e encerrou a espera ao receber `pending`. O engine iniciou uma segunda
leitura. Registrou 1.001 MiB livres, abaixo do piso de 1.024 MiB, e foi
encerrado antes de emitir a resposta. O tempo de 48,94 s da leitura
verificada inclui a disputa com a segunda leitura.

O [patch de controle](evidence/basalt-ada-async-restore-control-reply-2026-12-10.patch)
valida os campos da resposta. Dois testes reproduziram o problema no
`ProcessEngine` do protótipo e passaram após a correção. Um pedido curto
terminou enquanto o engine simulado ainda respondia `pending`. Um
cancelamento liberou o prompt retido sem enviar `BGEN`. O Colab confirmou
a liberação da única L4 com 0,13 CU ainda no teto da rodada.
[Recibo da tentativa e dos testes](evidence/qwen4-l4-basalt-async-restore-2026-12-10.json).

#### Reserva de RAM compartilhada entre as leituras

O preload e a restauração normal agora pedem acesso à mesma reserva de
leitura. Antes de iniciar o worker, o preload registra a estimativa da
imagem e dos buffers temporários. A admissão considera os bytes ainda
não materializados. Cada cópia de KV verificada reduz esse saldo, pois as
páginas já gravadas passam a aparecer na telemetria de RAM do sistema.
O worker mantém a exclusividade até terminar, mesmo quando o saldo de
bytes chega a zero.

Um pedido longo que chega enquanto o leitor está ocupado cede a admissão
antes de alocar KV ou processar imagens. O servidor libera o slot e tenta
novamente. Pedidos curtos podem aproveitar os matches em RAM ou GPU,
ou processar o prompt com a GPU enquanto a leitura prossegue. Os testes
em CPU cobriram a disputa pelo leitor, a devolução da reserva, o
cancelamento sem remover a entrada do cache e a ordem de atendimento
quando chegam dois pedidos longos e um curto. Foram **47 verificações
de memória**, a suíte do store em arquivos e **93 testes de protocolo**.

O [patch de reserva](evidence/basalt-ada-async-restore-ram-reservation-2026-12-10.patch)
vem depois do patch de controle. A confirmação na L4 precisa repetir o
mesmo snapshot de 1.048.513 tokens, medir o TTFT dos pedidos sobrepostos
e confirmar o cancelamento durante a leitura e a integridade do cache.
[Recibo das verificações em CPU](evidence/qwen4-basalt-async-restore-ram-reservation-2026-12-10.json).

### Reproduzir a sobreposição após recarregar o runtime

O [probe de retomada](../scripts/probe_basalt_restore.py) usa o mesmo
fixture de 58.248 linhas e os mesmos dois pedidos de 36 tokens do
[controle](evidence/qwen4-l4-basalt-restore-io-2026-12-10.json).
Execute pelo WSL com o Qwen4 Orca Mix-33G Basalt já carregado em uma
L4, contexto de 1.048.576 e cota de disco de 20.480 MiB. A receita usa
essa cota também para a fila de gravação. Deixe a carga do Harness
terminar antes de iniciar e reserve o gateway para o ensaio. O contador
de chamadas ativas é agregado, então tráfego externo pode mudar o
TTFT e a origem do KV mesmo quando o script parte de um gateway ocioso.

```bash
uv run --frozen python -m scripts.probe_basalt_restore \
  --output /tmp/basalt-restore-seed.json
```

Confira no log nativo que o snapshot foi gravado e que o store privado
da VM retém os blocos. Completar a geração do marcador confirma o
fixture, e a gravação ocorre em outra etapa. O engine pode gravar o KV
durante o período sem requisições ou ao deslocar o histórico. Reaproveite
a carga `colab-qwen` documentada nesta página se precisar deslocá-lo.
Confira as gravações antes de parar o runtime. Com o [MCP da VM](MCP.md),
os seguintes comandos leem apenas a métrica do diretório, as linhas
relevantes do log e o digest da instalação gerenciada. O stdout do
Basalt anuncia o caminho do log nativo.

```bash
du -sB1 /content/models/qwen4-orca-33g-basalt/.basalt-conversations
engine_log=$(sed -n 's/^\[server\] engine log: //p' /content/serve.log | tail -n 1)
test -n "$engine_log" && grep -E 'conversation cache: ([0-9]+ tokens to disk|read [0-9]+ tokens from disk)' "$engine_log"
sha256sum /content/runtime-basalt-qwen4/bin/basalt
```

Reaplique o runtime na mesma alocação. Para medir com cache de páginas
Linux frio, use a operação **Parar runtime** e confirme a parada no
Control Plane. Na VM de teste, `sync` seguido de escrever `1` em
`/proc/sys/vm/drop_caches` remove páginas limpas do cache do kernel.
Registre a condição do SO e aplique o perfil de novo na mesma VM.
Use o digest do binário efetivo em `BASALT_BIN_SHA256`. O replay exige
o mesmo modelo, sessão e
endpoint, outro ID de operação e registros de parada e reaplicação.
[Documentação do kernel Linux](https://www.kernel.org/doc/html/v6.12/admin-guide/sysctl/vm.html#drop-caches).

```bash
uv run --frozen python -m scripts.probe_basalt_restore \
  --seed /tmp/basalt-restore-seed.json \
  --engine-sha256 "$BASALT_BIN_SHA256" \
  --output /tmp/basalt-restore-replay.json
```

O replay agenda os dois pedidos curtos aos **+7 s e +14 s** a partir
da admissão observada pelo gateway e os repete isolados após o restore.
O resultado inclui atrasos efetivos, TTFT de texto, ordem de término,
tokens de entrada, saída e cache e validação dos marcadores. Se o longo
terminar antes de um dos instantes, o recibo registra a janela de
sobreposição perdida. Em ambas as etapas, `--second-history` inclui um
histórico independente de cerca de 262K tokens. O replay o lança aos
**+10 s**, entre os dois pedidos do controle. Confirme espaço e a
gravação dos dois snapshots antes da recarga. A contagem do segundo
histórico observada no seed é o controle do replay.

O recibo do cliente deixa a origem do cache como `unverified`. Para
atribuir a leitura ao SSD, anexe o evento nativo de restore que informe
o comprimento do prefixo e o tempo de I/O. O hash do binário informado
pelo operador é comparado ao da release de referência. O ensaio de
dois históricos ou uma build candidata deve manter a diferença de
carga ou build junto com os resultados. Para a prova de cancelamento,
observe a leitura em andamento no engine, interrompa o cliente e
confirme que a próxima retomada recupera o marcador e o mesmo prefixo.
O probe só consulta o Control Plane e envia inferência. O cancelamento
do worker e a validação no Colab continuam sendo etapas do ensaio ao vivo.
