# Gwen na L4 · edição de 17 de dezembro de 2026

A pergunta que orienta este registro é simples. Se outra máquina subir a Gwen, como sabemos que ela está servindo a mesma versão?

O [recibo da sessão](evidence/gwen-l4-2026-12-17.json) separa a seleção que pode ser reutilizada dos dados observados durante a conversa. A seção `select` contém os campos de `POST /control/select`. Aplicar uma seleção pode iniciar uma alocação paga. Para verificar a configuração sem tocar no Colab, execute `uv run --frozen pytest tests/test_gwen_snapshot.py`.

## O que estava em execução

| Camada | Observação |
| --- | --- |
| Cliente | `GET /v1/models` anunciou `Gwen`. O nome técnico no backend era `Qwen4`. |
| Pesos | [Orca Mix-33G, visão e DFlash2](https://huggingface.co/Alefita/Qwen4-35B-A3B-Orca-Mix33G-Basalt/tree/159226e3013b97f8d253ed12e81953cfa95db83a). O tamanho observado foi 35.169.052.635 bytes. O SHA-256 vem do [adaptador de instalação](../src/collabosm/vm/basalt_qwen4.sh). Não repetimos a leitura integral dos pesos na sessão. |
| Motor | Basalt-Ada 0.7.2, revisão `06fd7ec` para SM89. O SHA-256 do executável do processo coincidiu com o do arquivo instalado, o recibo de build e o [catálogo de artefatos](../src/collabosm/data/runtime-artifacts.json). Os 200 arquivos de `serve/` listados no manifesto conferiram. |
| Patch do build | O digest do [lone-prefill-grid](evidence/basalt-ada-lone-prefill-2026-12-10.patch) conferiu com o recibo da VM. |
| Serviço | Visão disponível, 4 vagas de execução, teto de cache de 1.048.576 tokens. A configuração pediu cache em disco de 20.480 MiB e janela especulativa 8. A capacidade anunciada não mede a qualidade com o contexto cheio. |
| Identidade | O [texto inicial e o mecanismo de memória](../src/collabosm/gwen_identity.py) acompanham o código. A cor ativa era índigo. Edições pessoais da identidade, perfis, histórico, notas, chaves e recibos de acesso ficam no ambiente local. |

O catálogo começa em **820.000 tokens** para esta receita. Para reproduzir a seleção acima, use `l4/qwen4-35b-a3b-orca-33g-basalt` com os quatro valores do recibo. A seleção inclui os ajustes que diferem da instalação padrão. A revisão dos pesos e o artefato do motor continuam externos ao Git. Preserve o acesso ao modelo e aos artefatos ao migrar o projeto.

## Como o trabalho do Gemini entra na Gwen

A [campanha de 14 e 15 de dezembro](QWEN4_MAGNUM_OPUS_OZGRAFT_MOR.md) explorou um caminho alternativo a partir de `b9ea827aa`. Para ler os resultados junto aos [experimentos posteriores em H32](QWEN4_H32_HANDOFF.md), separe estas camadas.

| Trabalho recuperado | O que podemos reproduzir | Limite |
| --- | --- | --- |
| [Gauge e prefetch](../src/collabosm/gauge_prefetch) | Setores, misturador, projeção dual e reservas DMA em intervalos semiabertos | Testes da política em Python. Sobreposição efetiva de transferências exige medição no dispositivo. |
| [OzGRAFT SIMD](../src/collabosm/ozgraft_simd) | H128 escalar e AVX2, produtos K2 e K3 em blocos de 128 | O formato usa escalas de ponto flutuante. A transformação precisa ser a mesma nos dois lados do produto. Um leitor H32 não pode consumir blocos H128 diretamente. |
| [Qwenputer e Norma9](../src/collabosm/qwenputer_norma9) | Compilador de referência, portas ternárias, fontes CUDA e testes de aritmética | O [script para L4](../scripts/prove_qwenputer_norma9_l4.py) inspeciona instruções do cubin e mede duas escritas PyTorch por iteração. O transporte da soma é calculado no host. Os 33.511 pares/s históricos não medem os kernels personalizados. |
| [Integração H32](../src/collabosm/oz_h32) | Ensaios de despacho de experts, janelas e aritmética com limites explícitos | A substituição experimental de experts em CLI não foi ativada na sessão HTTP observada. |

**Leitura da vazão.** No [ensaio final do Gemini](evidence/qwen4-l4-magnum-opus-final-2026-12-15.json), a requisição aquecida de 64 tokens ocupou 0,953 s de relógio, ou 67,19 tokens/s. O contador interno marcou 74,9 tokens/s. Com 32 requisições, os 88,77 tokens/s são a soma do lote. A média por requisição foi de 3,24 tokens/s. Esse ensaio usou outro pack. Nenhuma dessas taxas é uma promessa de desempenho para esta sala.

### Arquivo de patches

As variantes têm bases e trechos sobrepostos. Confira o alvo antes de aplicar qualquer alteração em uma cópia de pesquisa.

- Adaptação do serviço · [prefill](evidence/basalt-ada-lone-prefill-rebased-2026-12-14.patch), [restore](evidence/basalt-ada-async-restore-rebased-2026-12-14.patch), [resposta de controle](evidence/basalt-ada-async-restore-control-reply-rebased-2026-12-14.patch) e [reserva de RAM](evidence/basalt-ada-async-restore-ram-reservation-rebased-2026-12-14.patch).
- Caminhos de cálculo · [MoR](evidence/basalt-ada-ozgraft-mor-2026-12-14.patch), [megakernel](evidence/basalt-ada-ozgraft-megakernel-2026-12-14.patch), [dual-pipe](evidence/basalt-ada-dualpipe-megakernel-2026-12-14.patch) e [tri-pipe](evidence/basalt-ada-unified-tripipe-2026-12-15.patch).
- Integração · [final](evidence/basalt-ada-magnum-opus-final-2026-12-15.patch) e [wired](evidence/basalt-ada-magnum-opus-wired-2026-12-15.patch). A divergência entre a conversão H128 e o produto Q8 está detalhada na [auditoria H32](QWEN4_H32_HANDOFF.md).

### Testes locais

```bash
uv sync --frozen
uv run --frozen pytest -rs tests/test_gwen_snapshot.py tests/test_gauge_prefetch.py \
  tests/test_ozgraft_simd.py tests/test_qwenputer_norma9.py
```

A instalação de desenvolvimento inclui NumPy. Em Linux x86-64 com AVX2 e compilador C, o teste SIMD compila a biblioteca em diretório temporário e compara as rotinas vetoriais com a referência. Em outros ambientes o teste indica o motivo da omissão. Para uso direto, compile com `cc -O3 -mavx2 -shared -fPIC src/collabosm/ozgraft_simd/ozgraft_simd.c -o /tmp/libozgraft_simd.so -lm` e forneça esse caminho como `Path` a `load_lib`. O ensaio CUDA separado depende de nvcc, cuobjdump e PyTorch com CUDA.
