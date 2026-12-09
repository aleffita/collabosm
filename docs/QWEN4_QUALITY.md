# Qualidade e diagnóstico do Qwen4

[Avaliação do Qwen4](QWEN4_EVALUATION.md) contém o protocolo de AIME 2025,
HumanEval e vazão com o checkpoint W4A16 pinado. O relatório A100 de 6 de
dezembro usava vLLM `0.35.0rc1.dev354`, MTP e janela de 131K. Ele documenta
um perfil histórico. O pin do wheel, o placement e a janela atuais estão em
[Runtimes e memória](RUNTIME_MEMORY.md).

O vLLM pinado pode escolher `BLNHC` ou `BLHNC` para o cache do indexador.
O bootstrap registra o layout resolvido quando consta do log. Se uma regressão
aparecer nas tarefas publicadas, compare layouts com o checkpoint, sementes,
KV, MTP e placement fixos. A issue abaixo registra um caso com outro checkpoint
QSA. [Issue vLLM #61225](https://github.com/vllm-project/vllm/issues/61225) ·
[Seleção do layout](https://github.com/vllm-project/vllm/blob/8fd55d77fceec38d4d3367dbfca98f33733f88fc/vllm/v1/attention/backends/utils.py#L380).

Para depurar um pedido específico, `scripts/bench_control.py --case-file`
reenvia o mesmo corpo ao gateway e registra hashes, tokens e tempos. Use o
resultado das tarefas publicadas para comparar a qualidade entre perfis.
