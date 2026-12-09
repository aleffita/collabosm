# Avaliação do Qwen4 e custo por GPU

O estudo compara o mesmo checkpoint privado W4A16 na revisão
`a0139e2daef27addbc04bc67d589b35ed56be90c`. A janela configurada dos perfis é
1.048.576 tokens. Os ensaios de qualidade usam as tarefas publicadas AIME 2025 e
HumanEval do Inspect Evals.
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

## Reprodução

```bash
uv run --script scripts/evaluate_qwen4.py \
  --reference /mnt/d/repos/colab-qwen --out /mnt/d/tmp/qwen4-evals/L4-RAM
uv run --script scripts/plot_qwen4_pareto.py \
  /mnt/d/tmp/qwen4-evals/L4-RAM /mnt/d/tmp/qwen4-evals/A100-RAM \
  --out /mnt/d/tmp/qwen4-evals/pareto
```

O benchmark usa um runtime já iniciado pelo Control Plane. O arquivo de resultado
guarda a configuração efetiva e os recibos deixados pelo protocolo. Para HumanEval,
o WSL deve conseguir acessar o Docker Engine. Logs completos ficam no diretório
local do ensaio. Publique somente medidas agregadas e metadados necessários para
reproduzir a comparação.
