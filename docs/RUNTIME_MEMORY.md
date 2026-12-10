# Runtime, memória e evidências do Qwen4 na L4

Registro técnico de memória e runtimes para **Qwen4 na L4, com janela de
1.048.576 tokens**. A análise de qualidade e custo está em
[Avaliação do Qwen4](QWEN4_EVALUATION.md).

Comparação fonte-a-fonte de Basalt, Basalt-Ada e Strata para a Orca na L4:
[veredictos, pins e critérios de elegibilidade](QWEN4_BASALT_STRATA_L4.md).

## Escopo e identidade dos artefatos

Os dois artefatos autorizados são os abaixo. Resultados de outros quantizadores, outros modelos ou GPUs ajudam a escolher uma técnica, mas não validam estes checkpoints.

| Uso | Repositório e revisão imutável | Identidade relevante |
| --- | --- | --- |
| llama.cpp | [`orcarouter/Qwen4-35B-A3B-abliterated-GGUF@b2a21ecd9c38ee6ce71a56015c21cadd74d0a40a`](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF/tree/b2a21ecd9c38ee6ce71a56015c21cadd74d0a40a) | Arquivo usado: `Qwen4-35B-A3B-abliterated-Mix-33G.gguf`. Preservar a quantização e o modelo. |
| vLLM | [`Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM@a0139e2daef27addbc04bc67d589b35ed56be90c`](https://huggingface.co/Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM/tree/a0139e2daef27addbc04bc67d589b35ed56be90c) | Privado; metadados consultados com a autenticação já existente, sem registrar credenciais. `Qwen4MoeForConditionalGeneration`, ativações BF16, pesos `compressed-tensors` INT4, PLE FP8. |

Os metadados privados consultados somam 42.281.667.704 bytes de tensores: aproximadamente 39,4 GiB, dos quais aproximadamente 19,1 GiB são a tabela PLE. Restam aproximadamente 20,3 GiB fora da PLE. Esses valores descrevem armazenamento dos tensores; alocação de execução também inclui padding, estados recorrentes, índices, KV, buffers temporários, CUDA graphs e bibliotecas. GiB significa 2³⁰ bytes. A arquitetura e a conversão declaradas estão no [`config.json` privado](https://huggingface.co/Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM/blob/a0139e2daef27addbc04bc67d589b35ed56be90c/config.json) e no [README da mesma revisão](https://huggingface.co/Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM/blob/a0139e2daef27addbc04bc67d589b35ed56be90c/README.md); o leitor precisará de acesso ao repositório.

## Pins e cadeia de instalação

A fonte operacional é o [manifesto de artefatos](../src/collabosm/data/runtime-artifacts.json), com o [resolvedor](../src/collabosm/runtime_artifacts.py) e o [lock de dependências](../src/collabosm/data/vllm-cu132-py312.lock). O cache endereçado por SHA-256 e a cópia opcional no Drive permitem reutilização sem compilar a cada VM. Um arquivo existente só é reutilizável se tamanho e hash corresponderem. O manifesto preserva b12973 para reproduzir a linha de base.

| Componente | Pin | Compatibilidade e verificação |
| --- | --- | --- |
| llama.cpp atual | [`b13099`, commit `6668410446f992b372f645730ba25ec98c2439ea`](https://github.com/ggml-org/llama.cpp/releases/tag/b13099) | Binário Linux x86-64 CUDA 12.8; glibc mínima observada 2.38. SHA do arquivo conferido localmente, `--version` executado no WSL; ensaios L4 abaixo. |
| llama.cpp anterior | [`b12973`, commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`](https://github.com/ggml-org/llama.cpp/releases/tag/b12973) | Preservado como proveniência da primeira execução e da linha de base com atenção em CPU. |
| vLLM | [`8fd55d77fceec38d4d3367dbfca98f33733f88fc`](https://github.com/vllm-project/vllm/tree/8fd55d77fceec38d4d3367dbfca98f33733f88fc), versão `0.35.0rc1.dev641+g8fd55d77f` | Wheel Linux x86-64 CUDA 13.2, ambiente Python 3.12 isolado; SHA e resolução binária de dependências verificados. Instalação e testes de GPU em andamento. |
| Dependências Python | `vllm-cu132-py312.lock`, SHA-256 `34b43800c97a47caded59100d5433c010855088d726f042e93e658395c1d91e5` | Inclui Torch `2.14.0+cu132` e FlashInfer Python `0.7.6.post1`; instalação com hashes e sem build de fontes. |
| Compatibilidade CUDA por aplicação | [`cuda-compat-13-2_595.112.13-1ubuntu1_amd64.deb`](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-compat-13-2_595.112.13-1ubuntu1_amd64.deb) | Extração em diretório próprio e `LD_LIBRARY_PATH` do processo; não substitui o driver de kernel. Exige teste real `cuInit` e versão da API CUDA antes de prosseguir. |

O conjunto CUDA 12.8 do b13099 tem estes arquivos imutáveis:

| Arquivo | Bytes | SHA-256 |
| --- | ---: | --- |
| [`llama-b13099-bin-ubuntu-cuda-12.8-x64.tar.gz`](https://github.com/ggml-org/llama.cpp/releases/download/b13099/llama-b13099-bin-ubuntu-cuda-12.8-x64.tar.gz) | 230.578.929 | `360c79f4cb79da97e8f3ed77a017b7c9354f4645aee6920a029053c1197c9cf4` |
| [`cudart-llama-b13099-bin-ubuntu-cuda-12.8-x64.tar.gz`](https://github.com/ggml-org/llama.cpp/releases/download/b13099/cudart-llama-b13099-bin-ubuntu-cuda-12.8-x64.tar.gz) | 594.379.732 | `66d28f0e4087e57a95bbb4f5c4dff9b70f9c424d269abe7ecacef8556298c334` |
| [Wheel vLLM `dev641+g8fd55d77f`](https://wheels.vllm.ai/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm-0.35.0rc1.dev641%2Bg8fd55d77f-cp38-abi3-manylinux_2_28_x86_64.whl) | 216.969.137 | `0f6b29de42081412ad39f4e5db37017c7d92b4838bfa1f82bbe7580d31e59ff0` |

O engine b13099 foi baixado e seu hash calculado nesta estação. O `llama-server --version` extraído respondeu `1.1.1-dev (build 13099, commit 666841044)`, compilado com GNU 13.3.0 para Linux x86-64. `readelf` encontrou requisito máximo GLIBC 2.38. O hash do pacote cudart veio do digest publicado pela API da release; a validação de bytes ocorre no resolvedor ao baixá-lo. A VM L4 observada pelo coordenador tem glibc 2.39 e driver 580.82.07.

CUDA 13.2 requer cuidado adicional: o driver R580 da VM é anterior à família nativa R595. A [matriz NVIDIA de forward compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html) admite o pacote de compatibilidade 13.2 em R580 para os produtos elegíveis. O caminho por aplicação precisa passar no hardware efetivo; erros 803/804 não devem ser ignorados. Importar Torch com sucesso não comprova que todos os kernels do modelo funcionem.

**Correção de reprodutibilidade após o primeiro bootstrap vLLM:** o comando upstream `download-kernels` invocava instalação com upgrade de `flashinfer-cubin` e `flashinfer-jit-cache` fora do lock principal. O adapter agora substitui essa chamada por wheels com tamanho e SHA-256 fixados no manifesto: cubin `0.7.6.post1`, shim `0.7.6.post1+cu130` e somente o provider compatível com a GPU. Para L4, é o provider SM89 de 160.759.043 bytes, SHA-256 `cbfb3e0314f317312cbfaa10d3deea756f3e8953558bbb2ab50fc17dd7904add`. O cubin comum ainda contém todas as arquiteturas e ocupa 1.778.975.827 bytes; restringir o provider não elimina esse pacote. O [CLI FlashInfer fixado](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/flashinfer/__main__.py) seleciona cu130 como a versão publicada do mesmo major mais próxima abaixo de CUDA 13.2. Isso é uma escolha explícita de compatibilidade de kernels, não uma substituição do Torch cu132.

O shim declara seis providers em seus metadados, mas o próprio upstream oferece `--mode minimal --sm sm89` com instalação sem dependências dos outros cinco. A verificação do adapter aceita somente essa ausência deliberada, para a versão exata do shim, e continua exigindo o provider selecionado, versões coerentes e todas as outras dependências. A correção tem testes locais sem GPU; o primeiro bootstrap já em execução não foi alterado, e a integração completa desse fechamento de kernels ainda exige novo ensaio. URLs, tamanhos e digests foram conferidos na [release FlashInfer v0.7.6.post1](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.6.post1). Não há justificativa para compilar esses runtimes em GitHub Actions ou em toda inicialização de VM; o [build de manutenção](../scripts/build_llama_artifact.sh) é uma operação explícita.

Fixar os pacotes de kernels não comprova cobertura de todas as formas, flags e caminhos do modelo. Ainda é preciso observar se a execução efetiva solicita JIT adicional, registrar o cache resultante e separar tempo de preparação de throughput sustentado.

## llama.cpp: mover pesos e manter a atenção na GPU

Qwen4 tem especialistas roteados, especialistas compartilhados, atenção esparsa, estado recorrente e PLE. Cada classe de memória precisa de uma política própria. `--n-cpu-moe` seleciona os tensores dos especialistas roteados; não transfere automaticamente os especialistas compartilhados. O padrão de nomes pode ser conferido no [código de parâmetros b12973](https://github.com/ggml-org/llama.cpp/blob/b12973/common/common.h#L1296) e na [implementação Qwen4](https://github.com/ggml-org/llama.cpp/blob/b13099/src/models/qwen4exp.cpp).

`--no-kv-offload` / `-nkvo` também afeta a colocação do cálculo de atenção. Não é apenas uma decisão sobre onde guardar bytes de KV. O [grafo de atenção](https://github.com/ggml-org/llama.cpp/blob/b12973/src/llama-graph.cpp#L3363) coloca em CPU o trecho entre armazenamento de KV e saída da atenção quando esse offload está desativado. Na L4 com poucas vCPUs, isso pode dominar a latência mesmo que muitos pesos estejam na GPU.

O b13099 contém a [correção de sparse flash attention CUDA para KV q8_0, PR 33682](https://github.com/ggml-org/llama.cpp/pull/33682), commit `9b2d8001a3c9a1451e5de7cc480833801b8f4b82`. Esse é um motivo concreto para testar atenção e KV q8_0 na GPU com o mesmo GGUF. A correção não transforma o caminho com atenção em CPU em atenção CUDA.

O [cache MoE upstream b13099](https://github.com/ggml-org/llama.cpp/blob/b13099/docs/moe-cache.md) mantém especialistas escolhidos em VRAM e busca os demais quando necessários. O valor padrão de `--moe-cache-mib` é zero. Com cache habilitado e `--moe-cache-cpu-share 0`, misses são transferidos e calculados na GPU; uma fração de CPU positiva habilita trabalho de misses em CPU. A política combina frequência e recência. Prefill com lotes maiores segue um comportamento diferente do decode, de modo que um único número de cache não implica a mesma taxa de acertos em ambas as fases.

Para Linux, `mmap` não garante que todos esses pesos sejam memória host fixada para DMA. Modos de carregamento/pinning e I/O direto possuem custos e restrições distintos; a melhoria de pinning automático documentada para Windows não prova comportamento idêntico no Colab Linux. Quando os pesos cabem na RAM disponível, RAM → VRAM evita tratar SSD como caminho quente. SSD amplia capacidade; sua latência precisa ser medida.

Estimativa de planejamento, **não medição de alocação**: para dez camadas QSA, dois heads KV de dimensão 256 e K+V, 1.048.576 posições em q8_0 demandam aproximadamente 10,625 GiB de KV principal. Índices e representação comprimida podem acrescentar aproximadamente 2,66 GiB, além de estados recorrentes, alinhamento e buffers. A referência estrutural é a [memória híbrida com índices](https://github.com/ggml-org/llama.cpp/blob/b13099/src/llama-memory-hybrid-idx.cpp). O log de alocação da execução prevalece sobre essa conta.

Perfil de estudo atual: contexto 1M, `--fit off`, uma sequência, atenção/KV na GPU em q8_0, os quarenta grupos de especialistas roteados em host, MTP desligado e visão em CPU. Os ensaios compararam cache de especialistas de zero e 1.024 MiB. O tamanho do cache precisa deixar espaço para KV, buffers de prefill e CUDA; ocupar toda a VRAM aparente durante idle não demonstra segurança com carga.

## Medições locais: o que foi observado

Receipts JSON não secretos foram lidos de `D:\tmp\collabosm-evidence`. Os valores abaixo foram transcritos para este documento para que a conclusão não dependa da permanência dessa pasta temporária. Os ensaios usaram o Mix-33G exato na L4. São **amostras individuais**, com 96 tokens gerados nos três perfis comparáveis; não são uma distribuição de desempenho nem um teste de contexto cheio.

| Receipt / perfil | Prompt processado | Prefill (tok/s) | Decode (tok/s) | Observação |
| --- | ---: | ---: | ---: | --- |
| `llama-l4-inference.json`, primeira chamada b12973 | 30 | 2,227 | 0,700 | Só quatro tokens de saída; chamada inicial de 18,53 s. |
| `llama-l4-warm-baseline.json`, b12973, atenção CPU, 13 grupos de especialistas CPU, cache 0 | 39 novos, 13 em cache | 11,743 | **0,785** | 96 tokens; base de comparação com prefixo parcialmente reutilizado. |
| `llama-l4-profile-c.json`, b13099, atenção GPU, 40 grupos de especialistas host, cache 0 | 52, sem prefixo em cache | 4,747 | **12,285** | 96 tokens; 19,48 s de duração total da chamada. |
| `llama-l4-profile-c-cache1024.json`, b13099, atenção GPU, 40 grupos host, cache 1.024 MiB | 52, sem prefixo em cache | **17,319** | **11,904** | 96 tokens; aquecimento e execução diferem da chamada anterior. |

`llama-l4-props.json` registra `runtime_context=1048576` e `total_slots=1`. Isso comprova o contexto **configurado reportado nessa observação**. Não comprova que um prompt de 1M tenha sido processado, que todas as posições tenham KV ativo residente ou que a recuperação de informação a essa distância tenha sido validada. Os receipts de throughput não contêm uma cópia completa de todos os parâmetros e propriedades de cada processo; a próxima qualificação deve associá-los explicitamente.

O decode observado mudou de 0,785 para 12,285 tok/s, aproximadamente 15,6 vezes, mas simultaneamente mudaram runtime, colocação de atenção e colocação de especialistas. Não é uma estimativa causal isolada de uma flag. A amostra com cache 1.024 MiB teve decode aproximadamente 3,1% menor e prefill maior; com uma chamada por configuração e aquecimento diferente, isso não estabelece uma preferência permanente. Os testes em andamento devem decidir.

| Receipt | SHA-256 |
| --- | --- |
| `llama-l4-inference.json` | `1114eef704dd5dd173e78e5d9f50272163e45c2eefa5c97d5a53b9ad2848d867` |
| `llama-l4-props.json` | `f38a0a24f544cc19cdca9fb46a4479dcb23f08afe5ae6e806e6bafb393178abd` |
| `llama-l4-warm-baseline.json` | `7d009256c001c4c65c8b53ad0967293d8f48283ff9313143a68d73aaf255b808` |
| `llama-l4-profile-c.json` | `b38e0f651e23a1ba2f35ebe23c3c95b371d80862cae2ced2c6cb5dd846894310` |
| `llama-l4-profile-c-cache1024.json` | `c38510af5db562678a5c15022ef8e722eab241b89e0cc35316b83e936816cfd4` |

## vLLM: duas hipóteses de memória que preservam o checkpoint

Os perfis abaixo são candidatos sustentados pelo código do wheel fixado, ainda sujeitos a execução completa no checkpoint privado. Flags ilustram a política de memória; o adapter mantém autenticação, bind em loopback, diretório do checkpoint na revisão fixa e publicação da API.

### A. PLE em RAM, especialistas por UVA e KV NVFP4 na GPU

No pin atual, QSA exige ativações BF16. O [backend NVIDIA QSA](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/models/qwen4_exp/nvidia/qsa.py#L438) admite KV NVFP4 com dimensão 256 e SM89, usando o caminho FlashInfer apropriado. O [indexador](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/models/qwen4_exp/nvidia/qsa_indexer.py#L165) admite cache FP8 no SM89. Isso é suporte de implementação, não um benchmark do checkpoint privado.

O [offloader UVA](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/model_executor/offloader/uva.py#L95) mantém pesos em host e oferece uma visão acessível pela GPU. Não significa executar GEMM dos especialistas na CPU. O filtro `experts` restringe a política aos parâmetros correspondentes. A implementação [prefetch](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/model_executor/offloader/prefetch.py#L438) trabalha com tensores/grupos de camadas inteiros; não se deve presumir que transfira apenas os oito especialistas escolhidos por token.

```text
--dtype bfloat16
--max-model-len 1048576
--max-num-seqs 1
--max-num-batched-tokens 2048
--gpu-memory-utilization 0.94
--kv-cache-dtype nvfp4
--attention-config {"indexer_kv_dtype":"fp8"}
--engram-config {"cpu_offload":true,"dp_shared_memory":false}
--offload-backend uva
--cpu-offload-gb 10
--cpu-offload-params experts
--enable-prefix-caching
--disable-flashinfer-autotune
--compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}
```

Cada JSON acima é **um único argumento**; ao integrar ao adapter, usar a lista JSON `VLLM_EXTRA_ARGV`, sem repartir objetos pelo shell. MTP permanece desligado na primeira qualificação. `--kv-cache-memory-bytes` é a flag de orçamento explícito, mas um teto arbitrário de 2,5 GiB não demonstra capacidade de KV para 1M. Nesse pin, orçamento explícito substitui o cálculo por utilização; consultar a [configuração de cache](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/config/cache.py).

**Estimativa**, a confirmar nos logs: 20,3 GiB fora da PLE − 10 GiB transferidos para host + aproximadamente 8 GiB de KV/índices em NVFP4 + 1,5–3 GiB de workspace resulta em aproximadamente 19,8–21,3 GiB de VRAM. A granularidade dos parâmetros pode ultrapassar a quota nominal de offload. Em host, 19,1 GiB PLE + 10 GiB pesos + 4–6 GiB de runtime dão aproximadamente 33–35 GiB, antes de picos de carregamento. Se faltar VRAM, testar 12 GiB de UVA; se sobrar margem estável, testar 8 GiB para reduzir tráfego PCIe. São decisões condicionadas à medição.

A [configuração Engram](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/config/engram.py) mantém PLE em CPU por padrão. O modo de disk offload é uma alternativa de capacidade, com latência própria; não deve ser ativado automaticamente quando a tabela cabe em RAM. A PLE não é o KV de atenção.

### B. HiSparse para histórico ativo em host, com buffer de atenção na GPU

HiSparse é uma hipótese diferente: manter o histórico KV completo na RAM e transferir as linhas selecionadas pela atenção esparsa para um buffer em GPU. O [QSA HiSparse](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/models/qwen4_exp/nvidia/qsa_hisparse.py) e o [conector](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py) implementam esse caminho. O pin atual rejeita a combinação HiSparse + KV NVFP4; usar KV FP8 neste ensaio e preservar o gerenciamento híbrido exigido pelo modelo.

Além dos parâmetros comuns de contexto, BF16, uma sequência, batch 2.048, Engram e graphs do perfil A, substituir sua política KV/offload por:

```text
--kv-cache-dtype fp8_e4m3
--attention-config {"indexer_kv_dtype":"fp8","hisparse_config":{"device_buffer_size":4096,"eager_host_mirror":true}}
--kv-transfer-config {"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":16}}
--offload-backend uva
--cpu-offload-gb 2
--cpu-offload-params experts
--scheduler-reserve-full-isl
```

`device_buffer_size=4096` representa posições/linhas do buffer, **não 4.096 MiB**. Estimativa inicial: KV principal FP8 de aproximadamente 10 GiB em host; pool de 16 GiB reserva folga. Host aproximado: PLE 19,1 + pool KV 16 + pesos UVA 2 + runtime 5 ≈ 42 GiB. VRAM aproximada: 20,3 − 2 GiB de pesos, mais índices, buffer ativo e workspace, possivelmente 20–22 GiB. Picos e arredondamento podem invalidar essa conta. O ganho esperado de capacidade é verificável; ganho de velocidade precisa ser medido.

O [validador de configuração](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/config/vllm.py#L2098) impõe restrições do caminho HiSparse. Não acrescentar `--disable-hybrid-kv-cache-manager`. Não combinar casualmente com outro conector ou com offload convencional de prefixos. A mensagem do conector sobre concorrência em regime estável para **1.048.576 tokens por request** precisa indicar capacidade de pelo menos uma sequência.

## Capacidade, max-model-len e cache secundário são medidas diferentes

`max-model-len=1048576` permite ao scheduler aceitar comprimentos até esse limite; não constitui prova de memória física suficiente. O ensaio deve registrar a quantidade de tokens do cache ativo e a concorrência máxima calculada para aquele comprimento. HiSparse precisa demonstrar o histórico ativo em host e seu buffer em dispositivo; NVFP4 precisa demonstrar o orçamento do cache em GPU.

`--kv-offloading-size` convencional representa armazenamento secundário para reutilização de KV/prefixos. Ele não prova que o modelo consiga executar a atenção de uma única sequência ativa de 1M. Somar 19,1 GiB de PLE, 16 GiB de pesos transferidos e 24 GiB de cache secundário já daria aproximadamente 59 GiB de RAM antes do runtime, incompatível com um orçamento host de aproximadamente 53 GiB. Esse é um erro de composição de budgets, não uma propriedade necessária do modelo. A [documentação de argumentos vLLM](https://docs.vllm.ai/en/latest/configuration/engine_args/) deve ser lida junto com o código fixado, pois `latest` pode avançar.

Um modelo carregar e responder a um prompt curto valida integração básica. Qualificar o alvo 1M exige ainda: preservar a janela nos parâmetros efetivos; registrar capacidade do cache; executar comprimentos progressivos até o alvo; medir prefill, decode, picos de RAM/VRAM, erros e recuperação de informação. Cache aquecido, comprimento de prompt, tokens em cache, número gerado, template e MTP devem acompanhar cada resultado. Nenhum throughput neste documento prova desempenho com 1M de tokens ocupados.

## MiniMax MFlashKV: técnica relevante e limites de aplicação

O trabalho recente é [MFlashKV, arXiv:2612.09588v1](https://arxiv.org/abs/2612.09588v1), submetido em 2026-12-06. Ele combina seleção de atenção antecipada aprendida pelo modelo, índice comprimido, páginas KV alinhadas e transporte GPU → SSD. A antecipação de duas camadas é parte do projeto/treinamento do modelo; não é uma flag que adicione essa capacidade ao Qwen4 existente.

O [código público fixado em `d9abc9d4d152347b2ddcc4bfca6352596f69c326`](https://github.com/MiniMax-AI/MFlashKV/tree/d9abc9d4d152347b2ddcc4bfca6352596f69c326) publica infraestrutura de I/O com requisitos como GPU Hopper ou posterior, RoCEv2/DOCA e GPUDirect RDMA; o alvo SSD também requer controle privilegiado do dispositivo e módulos de kernel. A L4 Ada e o disco virtual de uma VM Colab não satisfazem esse ambiente como um pacote pronto. O caminho não foi integrado ou validado para os dois checkpoints autorizados.

A aplicação prática imediata do princípio é separar histórico completo e conjunto ativo, mantendo a atenção na GPU e movimentando dados selecionados. HiSparse oferece um caminho de software já presente no vLLM fixado para investigar essa ideia com Qwen4. Isso não equivale a reproduzir a arquitetura, hardware ou resultados do MFlashKV. Resultados de outros modelos em 8 GB, como a [discussão llama.cpp 33665](https://github.com/ggml-org/llama.cpp/discussions/33665), também demonstram técnicas de offload sob outra quantização, sem provar a execução do Mix-33G ou do checkpoint privado em 8 GB.

## Critérios para promover um perfil

1. **Identidade:** revisão do checkpoint, hash dos runtimes/dependências/kernels e flags efetivas registrados; nenhum fallback silencioso para outro modelo, quantização, build ou contexto.
2. **Inicialização:** glibc, driver, CUDA compat e SM89 passam em testes reais; API responde e logs reportam 1.048.576 tokens e pelo menos uma sequência com capacidade de cache adequada.
3. **Memória:** registrar pico de RAM/VRAM durante carga, prefill e decode; preservar margem para workspace e requisições válidas. KV secundário não conta como prova de KV ativo.
4. **Desempenho:** repetir chamadas frias e quentes com o mesmo payload, explicitar prefix caching e tokens efetivamente processados; comparar mediana e dispersão. Só então variar cache, UVA e MTP, uma dimensão por vez.
5. **Contexto longo:** validar comprimentos progressivos, recuperação de informação e comportamento até o alvo 1M dentro do orçamento autorizado. Uma execução curta com a janela configurada passa apenas na etapa de integração básica.
6. **Operação:** retries reutilizam os mesmos arquivos íntegros e a VM existente; falha de inicialização preserva recursos segundo a política escolhida; encerramento e custo ficam reconciliados pelo Control Plane.

Enquanto esses critérios não estiverem satisfeitos, os perfis vLLM são candidatos e os números llama.cpp são receipts de ensaios, sem promessa de custo, velocidade sustentada ou qualidade em contexto cheio.

## Complemento: MTP, visão, DFlash2 e Strata, 2026-12-09

O requisito final foi explicitado: **visão e drafting habilitados, janela máxima de 1.048.576 tokens e investigação de 32 agentes concorrentes**. Os perfis anteriores sem MTP eram controles de diagnóstico. MTP nativo e DFlash2 são fontes alternativas de propostas; o servidor deve identificar qual foi efetivamente carregada e a taxa de aceitação. Empilhar seus nomes numa configuração não demonstra aceleração.

### Atualização dos pesos MTP e preservação dos checkpoints

O repositório oficial tem o commit [`e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, “Update MTP weights (1207)”](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d), de 2026-12-07 12:22:50 UTC. Também existe uma revisão posterior `c93e56b88723044caa5fb44d752795e41f7a0cc8` de 2026-12-08 com o mesmo título. A existência de uma atualização upstream não autoriza substituir silenciosamente os pesos fixados.

A API autenticada HF registra a revisão privada `a0139e2...` em 2026-12-06 12:51:33 UTC e a revisão Orca `b2a21ecd...` em 2026-12-04 08:17:06 UTC. Ambas antecedem essa atualização: preservar esses pins preserva também seu MTP antigo. Um novo sidecar opcional precisaria de identidade e receipt próprios; não se deve apresentar seu resultado como se os bytes do checkpoint original tivessem sido atualizados.

No vLLM fixado, a [implementação NVIDIA MTP](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/models/qwen4_exp/nvidia/mtp.py#L124) trata explicitamente `compressed-tensors`, remapeia os nomes do MTP e compartilha embedding/head com o alvo. O primeiro perfil nativo pode usar:

```text
VLLM_CONTEXT=1048576
VLLM_DRAFTING=mtp
VLLM_SPEC_CONFIG={"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}
VLLM_LIMIT_MM={"image":1,"video":0}
```

Remover qualquer `--language-model-only` do perfil efetivo para carregar a torre visual. As quotas acima permitem uma imagem e não representam validação de vídeo. MTP, visão e concorrência aumentam buffers e estados além do orçamento inicial. Em HiSparse, o buffer ativo também precisa acomodar as linhas extras da verificação; um valor seguro para decode simples não é automaticamente suficiente com MTP.

Para aliviar RAM sem trocar os bytes FP8 da PLE privada, o pin oferece:

```text
--engram-config {"disk_offload":true,"cpu_offload":false,"dp_shared_memory":false}
```

A [classe PLEDiskOffloadEmbedding](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/models/qwen4_exp/nvidia/ngram_embedding.py#L73) não aloca a tabela inteira. Ela conserva o dtype armazenado, localiza arquivo/offset das views mmap do safetensors e lê somente as linhas necessárias com `preadv`, usando staging host. Isso pode liberar aproximadamente 19,1 GiB de tabela fixada; page cache continua consumindo memória recuperável. Exige views respaldadas em arquivo e recusa dtype diferente ou armazenamento anônimo. O custo de I/O aleatório e de staging deve ser medido com o mesmo payload.

### Drafter DFlash2: identidade, licença e compatibilidade real

A fonte oficial é [`RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8). A revisão atual inclui [LICENSE Apache-2.0](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/LICENSE), corrigindo a lacuna existente em relatos anteriores. O [config fixado](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/config.json) define cinco taps `[19,23,27,31,35]` e janela deslizante de 2.048. O [model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/README.md) valida outro alvo NVFP4 em GB300 a 40.960 tokens, não estes checkpoints na L4 a 1M. Modificar o alvo por abliteração/quantização pode alterar aceitação.

| Artefato candidato | Revisão / arquivo | Bytes | SHA-256 publicado pela API HF |
| --- | --- | ---: | --- |
| Drafter oficial BF16 | `162f0a55...` / `model.safetensors` | 790.326.352 | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| Config oficial | `162f0a55...` / `config.json` | 2.072 | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` |
| GGUF comunitário Q8_0 | [`foobarbif@90c21e219ee542ceaf02bb5e55adaf34688e7c56`](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/tree/90c21e219ee542ceaf02bb5e55adaf34688e7c56) / `dflash2-Qwen4-35B-A3B-Q8_0.gguf` | 431.124.512 | `1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a` |

Os pesos do drafter não foram baixados nesta fatia de pesquisa. A estratégia é obter somente o formato necessário ao backend, pela revisão imutável, conferir tamanho/hash e armazená-lo no cache de conteúdo. Não baixar todos os GGUFs nem alterar a quantização do alvo.

**llama.cpp b13099:** o tipo `draft-dflash2` existe, mas a [PR Qwen4 específica 33695](https://github.com/ggml-org/llama.cpp/pull/33695) continuava aberta na consulta. Ela corrige captura do sinal de hyper-connection antes da atenção e conversão. Portanto, carregar um GGUF de drafter não qualifica sua semântica nesse release. Uma futura variante com a correção deve ter novo commit/build/hash e testar aceitação. A forma de CLI é `-md <drafter.gguf> --spec-type draft-dflash2 --spec-draft-n-max 3 --spec-draft-p-min 0`; é uma hipótese após corrigir os taps, não um perfil b13099 aprovado.

**vLLM `8fd55d77...`:** o [registro](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/model_executor/models/registry.py#L702) conhece `DFlash2DraftModel`, mas o [decoder Qwen4 NVIDIA](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/models/qwen4_exp/nvidia/model.py#L491) não implementa `EagleModelMixin` nem captura dos cinco taps. O [setter de aux layers](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/model_executor/models/interfaces.py#L1857) exige esse decoder e pode falhar, apesar da interface herdada pelo wrapper VL. O [speculator DFlash](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py#L89) também declara ausência de suporte direto a inputs multimodais. A sintaxe global seria `{"method":"dflash","model":"<diretorio-local-fixado>","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16"}`; esse pin não oferece um caminho Qwen4 completo comprovado apenas com flags. Preferir o MTP nativo para o ensaio imediato com visão.

### Strata atual: backend opcional preparado para ensaio

O [Strata v0.2.29, fonte `3f72fa282604d2405e00a73c928c5076bc0c0df0`](https://github.com/Niko1221/Strata/tree/3f72fa282604d2405e00a73c928c5076bc0c0df0), já tem Qwen4, MTP e DFlash2. A afirmação antiga de ausência geral de suporte Qwen4 não se sustenta no código atual. O [roteamento da família](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/terminal/strata_control/qwen4_family.py#L1395) usa o executável `strata` para GGUF e o executável `strata-q4-lite` para os containers `.strata`; essa distinção importa para visão. O [drafter Qwen4](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/terminal/strata_control/drafting.py#L270) usa o sinal correto `--draft-tap block-input` e registra suporte SM89.

Foram adicionados [adapter opcional](../src/collabosm/vm/strata_qwen4.sh), [preparador](../src/collabosm/vm/strata_qwen4_prepare.py) e a entrada `strata-qwen4-0177-cu130-linux-x86_64` no manifesto. Não há compilação na VM. Os dois arquivos de release foram baixados nesta estação e tiveram os hashes calculados:

| Arquivo de [v0.2.29](https://github.com/Niko1221/Strata/releases/tag/v0.2.29) | Bytes | SHA-256 |
| --- | ---: | --- |
| `strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda13.tar.gz` | 717.974.995 | `d158125045a892f4e403f633b00c272c32ff5de99dbc5c36f4581b9a098c7c41` |
| `strata-control-0.1.77-linux-x86_64.tar.gz` | 96.666.553 | `211d41214fe31399e2e84acf320ce56c974bf5eb5c000853a5e55165f6c9bc82` |

O feed e o manifesto do pacote CUDA 13.0 declaram SM89 e driver mínimo 580.65. `readelf` encontrou GLIBC máxima 2.34. O teste CPU real respondeu `strata 0.1.77`; o Python embarcado respondeu 3.12.15 e importou NumPy 2.5.3. `--help` imprimiu as opções e depois terminou com segmentation fault no WSL local; isso permanece registrado como limitação, sem convertê-lo em aprovação de execução L4. O instalador novo foi exercitado localmente com os arquivos reais e concluiu a validação/extração e seu smoke de versão sem GPU.

O arquivo Control informa commit embarcado `c6957016d3345de2c4e1c8121cbf5f11dc6e0250`; não é correto atribuir todo o binário ao commit do tag. Os dois helpers usados para split/MTP foram comparados byte a byte com a fonte `3f72fa282...` e são idênticos. Seus hashes constam no preparador. O `BUILD.json` do engine identifica a release e arquiteturas, mas não publica um commit de compilação; a identidade executável está fixada pelos hashes de release e arquivos.

Uma leitura limitada ao header do Orca Mix-33G fixado confirmou 912 tensores, 40 camadas alvo mais um bloco MTP e especialistas roteados Q4_K/Q5_K/IQ4_XS. Gate/up têm tipos iguais em todas as camadas, compatíveis com o layout nativo exigido pelo packer. O GGUF original tem **33.102.024.960 bytes**, SHA-256 **`3f21677a16d5177a5901701cd7f86680972b84541fdc41d906e1d90dd3538811`**. Isso é auditoria de formato; o carregamento completo ainda precisa passar na L4.

A preparação mantém três classes explicitamente diferentes:

1. **Alvo armazenado:** valida o SHA do original, cria trunk de quarenta camadas por cópia/split de linhas e compara tipo, tamanho e SHA de cada payload com a origem. A PLE continua no GGUF original. Nenhum requant de especialistas ou PLE é permitido.
2. **View de execução HC:** o [`iq_pack.py --compat-bf16`](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/terminal/tools/iq_pack.py#L231) dequantiza HC Q8_0 para BF16, com arredondamento e erro por tensor registrados. A exceção é restrita ao HC; outra conversão arredondada do alvo é recusada. Os bytes do GGUF/trunk permanecem os mesmos, mas isso não implica equivalência aritmética bit a bit entre backends.
3. **Propostas MTP:** o [packer MTP](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/terminal/tools/qwen4_mtp_rt.py#L167) converte suas projeções para Q8_0, exigido pelo [loader MTP](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/core/mtp.cpp#L521). Essa é uma conversão isolada do drafter, autorizada para ensaio: pode mudar aceitação, e o alvo verifica as propostas. Os especialistas MTP usam `--experts native`; regiões gate/up/down são comparadas à origem. Receipts registram hashes dos tensores MTP originais, saídas derivadas e ferramenta.

O perfil inicial opcional é:

```text
STRATA_QWEN4_DRAFTING=mtp
STRATA_QWEN4_SPEC=2
STRATA_QWEN4_KV_RESIDENT=32768
STRATA_QWEN4_EXPERT_CACHE=auto
STRATA_QWEN4_HOST_EXPERT_GIB=8
STRATA_QWEN4_RESERVE_MIB=1536
STRATA_QWEN4_PLE_IO=mmap
STRATA_QWEN4_PARALLEL_SLOTS=1
```

O argv mantém `--max-context 1048576 --kv int8 --kv-resident 32768`, histórico completo em RAM e janela ativa em VRAM, especialistas por mmap com orçamento host e visão em CPU. `--deterministic --no-pool`, roteamento sem tail skip e ausência de share CPU no prefill mantêm o cálculo de especialistas em GPU, com transferência dos misses; especialistas omitidos não são tratados como otimização. O ranking inicial de cache é **uniforme, 40×256**, não uma medição treinada ou um perfil emprestado de outro modelo. HTTP fica em `127.0.0.1:$PORT`; a chave é passada somente por ambiente ao servidor, fora de argv/config/log.

DFlash2 é uma alternativa `STRATA_QWEN4_DRAFTING=dflash2`: obtém somente safetensors/config oficiais fixados, prepara pack Q4_0 separado e exige 405.419.008 bytes/SHA `0396fbc9a0569ec33e3890408491ccb1dc7e5c2fc5e771a58763293beed21d29`, o pin do próprio Strata. Usa `--draft-tap block-input` e fallback `none`; não substitui silenciosamente MTP quando o carregamento falha. Também não altera o alvo. Sua taxa de aceitação com Orca ainda precisa ser medida.

### Concorrência de 32 agentes sem inventar capacidade

No llama.cpp b13099, [`llama-context.cpp`, linhas 397–400](https://github.com/ggml-org/llama.cpp/blob/b13099/src/llama-context.cpp#L397), define `n_ctx_seq=n_ctx` com KV unificado; sem isso divide por `n_seq_max`. Portanto, `-c 1048576 -np 32 --kv-unified --kv-unified-per-slot 1048576 --fit off` pode disponibilizar limite de 1M por slot com **um pool total de aproximadamente 1M**, não 32M de KV físico. Estados recorrentes e buffers especulativos ainda podem crescer com o número de sequências. A [lógica do servidor](https://github.com/ggml-org/llama.cpp/blob/b13099/tools/server/server-context.cpp#L5046) aplica também o teto de treinamento do modelo.

No adapter Strata opcional, pooling concorrente com esse contrato ainda não está qualificado. Solicitar `STRATA_QWEN4_PARALLEL_SLOTS=32` recusa antes do bootstrap e informa que os slots não foram reduzidos. Não se converte 1M em 32K por agente nem se promete RAM suficiente para 32 históricos completos. O ensaio de 32 agentes permanece no vLLM: registrar pool KV compartilhado, prefix reuse, TTFT por agente, throughput individual/agregado, filas e distribuição de comprimentos. Uma janela máxima de 1M por requisição pode coexistir com um pool físico muito menor que 32M e limites explícitos de admissão.

As medições HiSparse/MTP/visão e concorrência conduzidas depois dos receipts iniciais devem entrar com seus próprios receipts antes de substituir a tabela de resultados. Esta extensão prepara e documenta o próximo ensaio; não declara Strata ou DFlash2 vencedor na L4.

## Complemento: SGLang, RadixAttention e 32 agentes

Pesquisa delimitada em 2026-12-09: a [release atual SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) aponta para `168f85b3a1d85935da845cef2dd7fdd777329db1`. Foi baixado e verificado o wheel CPython 3.12/Linux x86-64 publicado no [PyPI](https://pypi.org/project/sglang/1.0.0/): `sglang-1.0.0-cp312-cp312-manylinux_2_34_x86_64.whl`, **44.660.587 bytes**, SHA-256 **`b4a3d63c0ec9ff3fe67bcf3f2cdf981e310ee31204ecf16c356a4b8b8412f47c`**. Seus arquivos Qwen4, HiSparse hook e WNA16 MoE foram comparados com a fonte desse commit e são idênticos. O wheel não publica commit em `_version.py`; a correspondência dos arquivos consultados é a evidência efetivamente obtida. Não foi instalado um ambiente SGLang nem compilado ou executado kernel.

Há um wheel pronto; compilar SGLang inteiro não é o primeiro passo necessário. Entretanto, suas dependências CUDA/kernels ainda precisariam de resolução e hashes próprios: o METADATA fixa, entre outros, Torch 2.14.1, Transformers 5.19.0, `compressed-tensors` 0.18.0, FlashInfer Python 0.7.4 e `sglang-kernel` 0.4.11. O lock vLLM existente não serve como lock SGLang.

| Aspecto do checkpoint privado exato | Evidência no pin SGLang | Implicação para L4/1M/MTP/visão |
| --- | --- | --- |
| Arquitetura e config | O wheel registra [`Qwen4ExpForConditionalGeneration`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/models/qwen4_exp.py#L2985) e configs `qwen4_exp`/`qwen4_exp_text`. A busca em todos os `.py` do wheel não encontrou `Qwen4MoeForConditionalGeneration` nem `qwen4_moe`, nomes do checkpoint privado. A fonte model/config de `main@f0707d2d2e98678a14206ce34abf7193644cd272` também não traz esses aliases. | Não é um checkpoint diretamente qualificado pelo nome/config. Exige adaptação explícita de metadados sem mudar pesos e auditoria do loader; não basta `--trust-remote-code`. |
| INT4 W4A16 g128/g32 | O [scheme WNA16 MoE](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16_moe.py#L66) admite `pack-quantized`, Marlin e capability mínima 80; o [seletor de schemes](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors.py#L1071) contempla grupos 32/128. | Há suporte genérico compatível com SM89 e os grupos do privado. Falta comprovar o carregamento dos nomes, regex de quantização e ignores do checkpoint exato, incluindo MTP. |
| PLE FP8 em host | A [implementação Qwen4](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/models/qwen4_exp.py#L975) mantém armazenamento BF16/FP8 em host e exige declaração explícita FP8 no config para offload. O privado já declara `ple_embedding_dtype=float8_e4m3fn`. | Componente plausível sem trocar a PLE; a composição de memória ainda precisa ser validada no loader adaptado. |
| MTP e torre visual | Existem o wrapper Qwen4 multimodal e [`Qwen4ExpForCausalLMMTP`](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/models/qwen4_exp_mtp.py#L28). | Suporte de arquitetura, sem receipt de execução do privado na L4. Não transfere automaticamente a qualificação do vLLM. |
| Indexador QSA FP8 | O [override Qwen4](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py#L77) exige CUDA SM90/SM100 para `--qsa-indexer-dtype fp8_e4m3`; SM89 é recusado. | O caminho FP8 do indexador usado pelo perfil vLLM não é transplantável com a mesma flag. Um fallback BF16 exige novo orçamento e benchmark. |
| Histórico ativo em host por HiSparse | O [validador HiSparse](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/arg_groups/hisparse_hook.py#L114) aceita DSA, DeepSeek V4 e MiniMax M3, e exige `--disable-radix-cache`. Qwen4 não está na lista aceita. | É um bloqueio concreto para reproduzir este perfil Qwen4 de 1M em host. Remover o guard não implementa pools, slot mapping e estados corretos. |

O [cookbook Qwen4 atual fixado em `f0707d2...`](https://github.com/sgl-project/sglang/blob/f0707d2d2e98678a14206ce34abf7193644cd272/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx#L269) tem um perfil experimental de experts paginados para outro checkpoint NVFP4. Ele limita KV a 16.384 tokens e foi medido numa placa de 96 GB, não numa placa física de 16 GB. Não valida nosso W4A16, L4, janela 1M ou RAM do Colab. Também não autoriza trocar o checkpoint privado pelo NVFP4 sugerido ali. Com esses bloqueios, um quarto adapter aumentaria a superfície operacional antes de resolver a combinação necessária; fica condicionado a um port delimitado e testes do checkpoint exato.

**RadixAttention e prefix caching.** O [RadixCache SGLang](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/mem_cache/radix_cache.py#L282) organiza prefixos de tokens numa árvore e reutiliza os blocos/estados associados a caminhos comuns. A [APC do vLLM](https://docs.vllm.ai/en/latest/design/prefix_caching/) identifica blocos completos por hash encadeado do prefixo, tokens e dados adicionais, permitindo reutilização entre requisições. Ambos podem economizar prefill e memória de prefixos compartilhados; árvore radix não implica por si só TTFT, throughput ou capacidade superiores neste modelo/hardware. Decodificação de sufixos diferentes continua exigindo trabalho. Para Qwen4 híbrido, a validade da reutilização depende também dos estados recorrentes e da PLE, além do KV de atenção.

[HiCache](https://docs.sglang.io/docs/advanced_features/hicache) estende a hierarquia de armazenamento/reutilização de prefixos; não deve ser confundido com HiSparse, que serve linhas selecionadas de um histórico ativo fora da GPU. Nenhum dos dois converte um pool físico de 1M em 32 históricos independentes de 1M. Se os 32 agentes partilham um prefixo realmente idêntico e o backend compartilha seus estados corretamente, esse prefixo pode ocupar menos que 32 cópias; sufixos, estados por sequência, buffers de MTP e margem de scheduler continuam consumindo memória.

O teste útil para a decisão é: prefixo comum tokenizado estável (sistema, ferramentas e contexto), primeira rodada fria e segunda rodada quente, 32 sufixos distintos, com contadores de cache e tokens novos por request. Registrar TTFT e decode por agente, throughput agregado, p50/p95, fila, total de tokens ativos e picos de RAM/VRAM. Comparar também prefixos independentes. Ganho de APC/radix deve aparecer nos contadores e na latência observada; não se presume pelo nome da tecnologia. Uma chamada 1M isolada e uma rodada de 32 agentes curtos são qualificações diferentes.

**Contrato HTTP Strata consultado no archive Control 0.1.77.** `serve/server.py` registra Chat Completions e Responses, usa `STRATA_API_KEY` como default da autenticação e aceita Bearer ou `x-api-key`. `serve/responses.py` mapeia reasoning effort e eventos de function/custom tool call e seus outputs. Responses é stateless: `previous_response_id` é recusado, e operações de recuperação/delete/cancel/compact por ID não são implementadas. Essas propriedades foram verificadas no código do archive com o hash acima; ainda exigem smoke no modelo exato. O mesmo escopo aparece no [servidor upstream](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/terminal/serve/server.py) e no [adapter Responses upstream](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/terminal/serve/responses.py).

Na integração do GGUF direto, verificar também o reconhecimento do dialeto Qwen4: o módulo `serve/qwen4_kind.py` usa `arch`/referência/nome de executável, enquanto o módulo de drafting também reconhece `family` e o trunk. A presença de uma rota HTTP não comprova que o config manual selecionou corretamente reasoning, parser de ferramentas e torre visual. Um smoke precisa cobrir resposta de texto, imagem, reasoning e ida/volta de ferramenta nas duas APIs antes de anunciar compatibilidade do backend.

## Perfil de uso na L4

O wizard inicia no quant privado W4A16 na L4. O catálogo prioriza Engram em RAM.
Os ensaios históricos abaixo foram feitos no perfil com Engram mapeado do SSD.
Esse perfil usa o checkpoint
`a0139e2daef27addbc04bc67d589b35ed56be90c` e o wheel vLLM `8fd55d77f`, com KV
NVFP4 residente, indexador FP8, 10 GiB de experts em UVA, Engram mapeado do SSD,
MTP de um token e torre visual com uma imagem por chamada. A janela configurada por
requisição é 1.048.576 tokens. O pool que o runtime informou tem 1.237.400 tokens ao
todo. O perfil usa no máximo 32 sequências agendadas, prefill em lotes de 512 tokens
e limite adaptativo de prefill longo de 256. Lote e fila acompanham a demanda no
mesmo processo. [Scheduler do vLLM no pin utilizado](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/config/scheduler.py).

| Ensaio na mesma L4 | O que foi medido |
| --- | --- |
| NVFP4 · 1 conversa · 256 tokens novos · páginas quentes | 26,65–27,17 t/s de decode observado pelo cliente, TTFT 1,21–1,23 s |
| NVFP4 · 4 conversas · 256 tokens novos por chamada · páginas quentes | 44,00–45,91 t/s agregados, incluindo prefill, TTFT p95 de 2,02 s |
| NVFP4 · 32 clientes independentes · 64 tokens novos por chamada | 32 de 32 concluídos, 88,98 t/s agregados incluindo prefill, TTFT p95 de 6,55 s |
| HiSparse · 32 clientes independentes · cerca de 2.100 tokens de entrada por chamada | 32 de 32 em duas rodadas. 28–29 t/s agregados, incluindo prefill. Outro perfil e outra carga |
| HiSparse · 1 conversa · MTP e visão desligados | 53,21–53,49 t/s de decode curto. Recuperação correta do marcador em 24.350 tokens de entrada |
| Orca Mix-33G · llama.cpp b13099 · MTP desligado · atenção e KV na GPU | 12,285 t/s de decode curto. O perfil anterior com atenção na CPU mediu 0,785 t/s |

O ensaio longo HiSparse terminou em CUDA OOM após 758,5 s. O buffer de logits limitado
a 64 MiB evitou o erro anterior daquele buffer. A falha seguinte foi uma alocação de
796 MiB em `gather_resident_rows`, ao preparar o histórico do prefill. A implementação
pinada monta uma visão temporária das linhas do contexto nessa passagem. O tamanho
do pool anunciado no boot não cobre esse workspace. [Caminho HiSparse QSA](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/models/qwen4_exp/nvidia/qsa_hisparse.py#L287).

A última fase desse ensaio HiSparse coincidiu com um stream curto da prova de navegação
no Chrome. O teste anterior, isolado, também falhou, no buffer de logits. No NVFP4,
a primeira tentativa aguardou 724,9 s até o limite de leitura do cliente e o runtime
continuou saudável. A segunda concluiu **999.986 tokens de entrada e 10 de saída**,
recuperou o marcador exato e entregou o primeiro token em **1.616,19 s**. A última
fase coincidiu com duas chamadas curtas de uso interativo. O contador de reuso de
prefixo permaneceu zerado nas amostras. Isso qualifica o caso de recuperação e explicita
o custo de reprocessar aproximadamente 1M tokens. As janelas curtas de métricas NVFP4
registraram **68,8% a 85,1% de aceitação de MTP** nas amostras coletadas.

A tabela Engram FP8 tem 19,07 GiB. Na leitura comparativa NVFP4, `mincore` mediu
0,32 GiB residentes antes e 8,61 GiB depois de ler 16 GiB de faixas do tensor. Os
pedidos de 256 tokens foram repetidos no mesmo processo. A média agregada com
prefill passou de 22,13 a 23,90 t/s com um cliente e de 41,85 a 44,95 t/s com
quatro. São duas rodadas por carga, com o aquecimento sempre depois da linha de base.
O cache de páginas é recuperável pelo Linux e o perfil evita fixar a tabela inteira
em RAM. O diagnóstico `engram_cache.py` mede as páginas e permite um pré-aquecimento
limitado por RAM disponível, sob demanda. O boot usa o cache normal do sistema.

O perfil escolhido atende uso interativo e concorrente sem reiniciar o runtime.
MTP/visão e o melhor resultado isolado do perfil de texto têm escopos próprios. A
inicialização em 1M e a vazão com 32 entradas curtas não qualificam 32 históricos
de 1M em paralelo. [Recibo resumido](evidence/l4-2026-12-09.json).

A L4 foi liberada após os streams. A CLI confirmou zero alocações. A diferença de
saldo registrada entre início e fim foi de 7,96 CU, dentro da autorização de 40 CU.

### L4 com HiSparse e prioridade para decode individual

Em uma rodada posterior, o checkpoint privado W4A16 permaneceu na mesma L4 e no
mesmo pin do vLLM. O perfil HiSparse usou KV FP8, Engram fixado em RAM, 11 GiB de
histórico em host, 3 GiB de offload UVA, utilização de GPU de 0,88, workspace de
índices de 64 MiB, prefill de até 1.024 tokens por lote e 32 sequências. O MTP
ficou desligado e a torre visual permaneceu configurada para uma imagem por
requisição. O runtime reportou **1.151.956 tokens de KV** entre host e GPU e
concorrência de **1,10×** para requisições de 1.048.576 tokens.

| Carga | NVFP4 com MTP de um token | HiSparse |
| --- | ---: | ---: |
| 1 conversa, mediana de decode em três streams de 256 tokens | 31,05 t/s | **41,64 t/s** |
| 8 conversas independentes, 256 tokens por resposta, vazão agregada com prefill | 60,66 t/s | **99,61 t/s** |
| 32 conversas independentes, 64 tokens por resposta, vazão agregada com prefill | 57,22 t/s | **80,49 t/s** |

Os 32 streams concluíram e o mesmo processo voltou a atender uma conversa
individual na sequência. A medição de decode isolado usou 433 tokens de entrada
por stream. A sonda recuperou o marcador com **262.130** e **524.300 tokens de
entrada**, com o primeiro token em 149,09 s e 257,29 s. Nesta rodada, a janela de
1.048.576 foi verificada na inicialização e a maior entrada executada foi de
524.300 tokens. [Medições e configurações](evidence/qwen4-l4-decode-hisparse-2026-12-09.json).

### L4 HiSparse: janela cheia e decode individual (2026-12-09)

Na sessão existente `b27b19`, sem criar ou liberar alocação, reapliquei o W4A16
`a0139e2daef27addbc04bc67d589b35ed56be90c` com o vLLM
`8fd55d77fceec38d4d3367dbfca98f33733f88fc` (`0.35.0rc1.dev641+g8fd55d77f`).
O perfil efetivo usou contexto e `max_model_len` 1.048.576, KV FP8 E4M3 em layout
BLNHC, HiSparse, host pool 10,25 GiB, offload UVA de experts pedido em 2,5 GiB
(2,57 GiB reportados), GPU a 0,88, lote de prefill 1.024, 32 sequências, indexer
64 MiB, MTP desligado e Engram em RAM. A torre visual ficou **desligada**; estes
resultados qualificam texto.

O log confirmou PLE FP8 em `weight_device=cpu, pinned=True` e Engram resolvido com
`cpu_offload=True` e `disk_offload=False`. O vLLM também emitiu o aviso de que
`VLLM_ENGRAM_CONFIG` é uma variável de ambiente desconhecida; a confirmação acima
vem da configuração Engram resolvida e da linha de carregamento PLE, não desse env.
HiSparse reportou 10,25 GiB de pool host para **1.072.896 tokens** (508 blocos,
10,2 GiB de fonte host) e 2,4 GiB para indexer/residente/hot pool compartilhado na
GPU (1.177 blocos; 2,37 GiB de memória KV disponíveis). O pool host excede o contexto
configurado em 24.320 tokens. O vLLM reportou `max_model_len=1048576`.

| Medição | Resultado |
| --- | ---: |
| Entrada compacta de 524.300 tokens, 524.600 bytes | 200 OK; usage 524.300 + 10 tokens; marcador recuperado; TTFT 346,90 s; 347,14 s total |
| Entrada compacta de 1.048.550 tokens, 1.048.850 bytes | 200 OK; usage 1.048.550 + 10 tokens; marcador recuperado; TTFT 847,10 s; 847,34 s total; 1.237,46 tokens de prompt/s pelo tempo total |

A entrada maior ficou 26 tokens abaixo do limite configurado e 24.346 tokens abaixo
da capacidade reportada para o pool HiSparse. Uma onda de oito pedidos independentes,
64 tokens de saída e 24 linhas de prefixo concluiu em 68,85 s enquanto a entrada
cheia ainda era processada. Foram 8/8 sucessos, TTFT p50 5,06 s, p95 8,15 s e
7,44 tokens/s agregados incluindo prefill. Portanto o TTFT de 847,10 s da chamada
cheia inclui essa sobreposição; não é uma rodada isolada.

Depois, sem reiniciar o processo, a sequência independente 1 → 32 → 1 concluiu
1/1, 32/32 e 1/1 pedidos de 64 tokens. A vazão agregada incluindo prefill foi
25,57, 96,24 e 25,02 tokens/s; TTFT p95 foi 1,06, 17,21 e 1,11 s. Três streams
isolados de 256 tokens tiveram `client_decode_tps` de 43,988, 43,992 e 44,004 t/s,
mediana **43,992 t/s**, com TTFT ~1,09 s. Esta carga usa o mesmo formato independente
de 24 linhas e 256 tokens da leitura HiSparse anterior, cuja mediana foi 41,64 t/s.

Durante os prefills, a RAM disponível ficou entre 1.946 e 2.058 MiB, sem swap e com
PSI full avg10 em 0,00; a L4 permaneceu até 21,6 de 23,0 GiB alocados, com utilização
observada de 100% durante cálculo. Ao terminar, o Control Plane reportou runtime
`ready`, zero pedidos ativos e link 200. O saldo real no Control API passou de
713,710 CU antes da reaplicação para 712,119 CU depois dos ensaios (queda observada
de 1,591 CU). Contra o saldo ancorado em 724 CU e o limite de 40 CU, o ledger marcou
11,881 CU usados e 28,119 CU restantes. A sessão e a VM permaneceram ativas.
[Recibo e detalhes estruturados](evidence/qwen4-l4-1m-hisparse-2026-12-09.json).

### BasinKV para o Orca Mix-33G

BasinKV usa o indexador QSA treinado do Qwen4 e move o KV frio para RAM
pinada. Um conjunto CLOCK em VRAM concentra os tokens ativos. O índice
na GPU continua crescendo com o contexto. O relatório do projeto mediu
**43,6 tok/s de decode e 1.433 tok/s de prefill a 256K na L4** com outro
GGUF Qwen4, KV host INT8 e uma camada de experts na CPU. O pico observado
foi de 22.326 MiB de 22.611 MiB utilizáveis. Os resultados publicados
de MTP vêm da A100 e da MI300X.
[Resultados do BasinKV no Qwen4](https://zellige.ai/research/basinkv-qwen4) ·
[Integração llama.cpp](https://github.com/zellige-ai/basinkv/blob/f5262a7d978e392f50db947af8769dd1ac7e10c1/integrations/llamacpp/README.md).

O patch do BasinKV `f5262a7d978e392f50db947af8769dd1ac7e10c1` foi
aplicado sobre llama.cpp `15dd330d5529f7fbb158f2b0a9e93cec5fbcf548` e o
`llama-server` compilou na mesma VM para SM89, com CUDA 13.0.88 e GCC
13.3. O GGUF Mix-33G e o projetor BF16 passaram pelo SHA-256 das suas
revisões de origem. O tensor Engram é IQ4_NL, com 11.520.258.048 bytes.

Em 819.200 tokens e um slot, a tentativa inicial com quatro camadas de
experts na CPU excedeu a VRAM ao reservar o buffer de compute do MTP.
Oito camadas permitiram servir o canário visual e manter o MTP, com
12,3 tok/s de decode no canário de texto. Reduzir o microbatch do MTP
para 128 permitiu inicializar quatro camadas com KV F16 no draft. A
primeira requisição ainda excedeu a VRAM ao alocar o workspace QSA.
O teste com cinco camadas concluiu as duas requisições visuais e de
texto com MTP e seguiu para a carga publicada.

O perfil com cinco camadas em CPU, `-b 2048 -ub 512` no alvo e
microbatch 128 no draft mediu 500 MiB de índice QSA na GPU, 80,62 MiB
para o conjunto CLOCK ativo e até 10.137,50 MiB de KV INT8 e índices
pinados em host. Com `mmap`, o processo tinha 34.374 de 2.812.564 páginas
do Engram presentes após o canário de 32.720 tokens. Com
`--load-mode none --lazy-mode off`, o loader alocou um buffer CPU
de 10.986,57 MiB para o tensor inteiro. Durante a leitura longa, a área
anônima correspondente registrou 11.250.420 KiB de RSS e zero swap.

Com dois slots de 819.200 e KV unificado, seis camadas em CPU ficaram
sem VRAM nos workspaces de prefill. Sete camadas e microbatch 64 no
draft abriram os dois slots, mas a alocação do estado QSA no segundo
pedido abortou. Nove camadas, mantendo microbatch 64 e o Engram eager,
concluíram a rajada 1 → 2 → 1 sem reinicialização. O custo de abrir
espaço para o segundo slot aparece no decode solo, de 62,2 tok/s
com cinco camadas para 47,15–48,01 tok/s com nove.
[Tentativas, amostras e residência](evidence/qwen4-l4-basinkv-2026-12-10.json).

## Outros aceleradores

O catálogo da CLI instalada anunciou T4, L4, G4, H100 e A100. O wizard exibe as
variantes A100 de 40 GB e High-RAM de 80 GB separadamente. A100, G4 e H100 oferecem
perfis candidatos para os Qwen4 alvo. T4 High-RAM oferece o GGUF Orca. A build
privada vLLM atual fica indisponível no T4 por falta de qualificação SM75. O pin
Blackwell usa o asset CUDA 12.8 do llama.cpp b13099 ou o cache FlashInfer SM120f, com
tamanho e SHA-256 no manifesto. A inspeção com `cuobjdump` encontrou `sm_120a` no
`libggml-cuda.so` do b13099 e `sm_120` nos dois módulos nativos principais do wheel
vLLM pinado. Essa inspeção confirma código para Blackwell dentro dos artefatos.
O Colab confirma cota, placa, memória e taxa na
alocação. [Colab G4 com RTX PRO 6000](https://github.com/ninehills/colab-qwen) ·
[Build oficial do llama.cpp b13099](https://github.com/ggml-org/llama.cpp/blob/b13099/.github/workflows/release.yml) ·
[FlashInfer 0.7.6.post1](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.6.post1).
