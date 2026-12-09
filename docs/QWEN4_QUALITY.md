# Qwen4 privado · fidelidade e latência em A100 e L4

| Controle | A100-40 GB do relatório de 2026-12-06 | L4 desta reconstrução |
| --- | --- | --- |
| Checkpoint | Repositório privado W4A16 do Milestone 0. O relatório não registra o SHA da revisão servida | Mesmo repositório. Revisão pinada `a0139e2daef27addbc04bc67d589b35ed56be90c` |
| Runtime | vLLM `0.35.0rc1.dev354` com MTP e APC | vLLM `0.35.0rc1.dev641+g8fd55d77f` com MTP e APC habilitados |
| Memória | PLE FP8 na RAM, janela 131K e 35.788 MiB de VRAM em uso | PLE FP8 mapeada do SSD, 10 GiB de experts em UVA e KV NVFP4 residente. Janela 1.048.576 |
| Decode isolado | 173,70 t/s no ensaio de 256 tokens | 26,65–27,17 t/s observados no cliente para 256 tokens, depois de aquecer as páginas Engram |
| Qualidade observada | Aritmética com três níveis de raciocínio e uma imagem sólida vermelha | Recuperação do marcador exato em 999.986 tokens. O relato de resposta incorreta no uso interativo ainda não tem o prompt e a saída com a configuração completa |

O relatório local `custom_qwen4_pipeline_report.md` foi usado como evidência do
Milestone 0. SHA-256 `c92f320430d1d92e6f8800cbd2ffdfc452163e27b1ba49c95f8d19f87f4e7325`.
O termo **FP8 PLE** nesse relatório identifica a representação do Engram. O documento
não fornece o dtype do KV, o layout resolvido ou as flags completas do servidor antigo.
Os checkpoints da A100 histórica e da L4 só podem ser tratados como byte a byte iguais
depois de recuperar o SHA da execução da A100.

A especificação da A100-40 GB é 1.555 GB/s de largura de banda de memória. A L4 tem
24 GB e 300 GB/s. No perfil L4, os experts em UVA também consomem a interconexão com
o host. A diferença de hardware e placement explica por que vale priorizar a
residência dos pesos no diagnóstico de velocidade. A latência observada ainda
depende do tamanho da entrada e das outras chamadas atendidas no mesmo momento.
[NVIDIA A100 Ampere](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) ·
[NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/).

O checkpoint privado pinado declara `Qwen4Tokenizer`, uma janela de 1.048.576 tokens
e PLE FP8 E4M3. Seu `generation_config.json` não fixa os principais parâmetros de
amostragem. A Qwen documenta `high` com preservação de raciocínio como padrão do
modelo de referência. Compare o payload completo, incluindo template, histórico,
mensagens de ferramenta, parâmetros de amostragem e `reasoning_effort`. Fixe o caso
antes de trocar a GPU. [Model card oficial](https://huggingface.co/Qwen/Qwen4-35B-A3B) ·
[Integração Qwen4 no vLLM](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b).

## Ordem dos ensaios

1. **Fidelidade e protocolo.** Repetir o prompt que divergiu com o histórico que
   o harness usou. Adicionar casos curtos verificáveis em PT-BR, incluindo
   `17 × 23 = 391`, uma resposta fundamentada em um texto pequeno e a identificação
   de cores. Rodar sem carga concorrente, com parâmetros explícitos e o mesmo
   checkpoint. Comparar primeiro respostas finais, depois TTFT, tokens de raciocínio
   e tokens de saída. Medir aderência a formato de ferramenta com chamadas benignas
   separadamente.
2. **Layout do KV.** O wheel pinado declara `BLNHC` e `BLHNC` para o indexador QSA.
   Uma issue upstream relata erro numérico com NVFP4 e `BLNHC` em outro checkpoint
   QSA. O layout do ensaio anterior da L4 não foi registrado. O wizard e a API agora
   aceitam a comparação explícita `BLHNC` e o bootstrap registra o layout escolhido
   quando o vLLM o informa no log. Manter todos os demais parâmetros entre as duas
   rodadas. Se o backend aceitar e a qualidade continuar divergindo, comparar FP8
   e MTP desligado em ensaios separados. Preservar a exigência de 1M ao avaliar
   capacidade. [Issue upstream sobre NVFP4/QSA](https://github.com/vllm-project/vllm/issues/61225) ·
   [Resolução de layout no wheel pinado](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/v1/attention/backends/utils.py#L380).
3. **Residência e passagem CPU/GPU.** Na L4, medir primeiro Engram FP8 em RAM
   contra o mmap atual. Manter KV, MTP e placement dos experts fixos. O vLLM
   documenta a sobreposição das leituras do Engram em RAM. Medir RAM disponível e
   aceitar o perfil após a torre visual e o pool de 1M iniciarem juntos. Depois
   experimentar prefetch assíncrono de grupos de layers contra UVA com o mesmo
   orçamento de memória. O backend prefetch reserva buffers de estágio na GPU e
   precisa de um ensaio de capacidade. [Engram no vLLM](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) ·
   [Configuração de offload no pin](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/config/offload.py).
4. **Latência interativa sob carga.** Medir 512, 1.024 e 2.048 tokens por lote de
   prefill com entradas curtas, 32K e uma entrada longa concorrendo com pedidos
   curtos. Registar TTFT p50/p95, intervalos de decode, uso de KV, preempções e
   acerto real de prefixo. Prefill maior pode melhorar o primeiro token da
   entrada longa e piorar o intervalo entre tokens dos demais clientes. A L4
   processou quase 1M tokens em cerca de 27 minutos e as amostras de APC ficaram
   zeradas. Preservar o limite de 1M e enviar o histórico de que a tarefa precisa.
   [Guia de prefill e decode](https://docs.vllm.ai/en/stable/configuration/optimization/).

## Repetir o mesmo pedido

O script `scripts/bench_control.py --case-file` usa uma instância pronta do gateway.
Ele envia o mesmo corpo a cada perfil selecionado no wizard. O recibo guarda hashes
do pedido e da saída, uso de tokens, TTFT, tempo até a primeira parte da resposta
final e correspondência exata se o caso tiver `expect`. Os recibos deixam de fora o
texto do histórico e da resposta.

```jsonl
{"id":"aritmetica-pt","request":{"messages":[{"role":"user","content":"Quanto é 17 × 23? Responda somente com o número."}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"reasoning_effort":"off"}},"expect":"391"}
```

```bash
uv run --frozen python scripts/bench_control.py --case-file casos.jsonl \
  --concurrency 1 --rounds 2 --output recibo.json
```

O primeiro candidato para fidelidade é o perfil histórico da A100 reproduzido com o
binário e parâmetros registrados. A escolha para uso interativo hoje pode usar A100
quando houver cota. A L4 mantém o perfil de KV residente com o ensaio de quase 1M
validado. A comparação controlada precisa dos dois recibos antes de promover um novo
layout de KV ou uma estratégia de offload.
