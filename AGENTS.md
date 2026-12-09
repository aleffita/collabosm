# collabosm

Leia [Contribuição](CONTRIBUTING.md) antes de alterar o projeto. Consulte
[Desenvolvimento](docs/DEVELOPER.md), [Runtimes](docs/RUNTIME_MEMORY.md) e [MCP](docs/MCP.md)
conforme a área.

- Rode o servidor e a CLI Colab no WSL, com a autenticação existente. Controle
  alocações pelo Control API e use SSH para comandos na VM. Conclua ou reconcilie
  operações de alocação e bootstrap antes de reiniciar o servidor.
- Respeite a autorização de GPU vigente. Libere somente a alocação de teste que você
  criou, pelo endpoint exato, após os streams. Confirme a ausência no Colab antes de
  encerrar a contabilização.
- Trate VM e runtime como recursos independentes. Gere a identidade com `colab new
  --gpu …` e persista o retorno antes do upload. Preserve a VM em falhas por padrão.
- Proteja credenciais e arquivos de estado. Mantenha o MCP local e execute seus jobs
  somente na alocação que iniciou o job.
- Preserve os pins e hashes dos artefatos. Build customizado é manutenção separada
  da VM de inferência. Scripts que publicam modelos exigem autorização de publicação.
- Para a validação de 1M, use o Orca Mix-33G ou W4A16 exato. Registre revisão, runtime,
  GPU, configuração efetiva, tamanho de entrada e saída, latência e vazão com cada medição.
