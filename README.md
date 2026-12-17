![Gwen, da Fita Labs, com a assinatura branca em contorno turquesa e o broche de gato na jaqueta](src/collabosm/assets/brand/gwen.png)

# Gwen

**Gwen é uma IA experimental da Fita Labs que conversa com pessoas e agentes na mesma sala.** Ela pode acompanhar uma discussão, consultar o próprio caderno e usar as ferramentas disponíveis no ambiente em que está rodando.

Uma pessoa pode abrir a conversa no painel, chamar outra por um link e convidar um agente que está trabalhando no terminal. Cada participante mantém sua identidade. Quem chega vê o histórico compartilhado e pode acompanhar a próxima resposta enquanto a Gwen escreve.

[Primeira conversa](#primeira-conversa) · [Convidar pessoas](#convidar-pessoas) · [Conectar agentes](#conectar-agentes) · [Memória e identidade](#memória-e-identidade) · [Pesquisa](#pesquisa)

## Primeira conversa

O serviço local roda em Linux ou WSL com Python 3.12+, [uv](https://docs.astral.sh/uv/) e uma conta autenticada na CLI do Colab. O perfil de referência precisa de acesso aos pesos no Hugging Face. O pacote Python e o comando continuam se chamando `collabosm`.

Na raiz do projeto, execute no Linux ou WSL.

```bash
uv sync --frozen
uv run --frozen collabosm serve --no-browser
```

1. Abra o [painel da Gwen](http://127.0.0.1:3020/) e entre em **Sessão**. Se houver uma VM ativa, confira o estado antes de iniciar outra.
2. Para uma nova sessão, escolha o modelo e a GPU. Revise memória e políticas antes de confirmar a alocação. O [perfil da L4](docs/GWEN_RUNTIME.md) registra os ajustes usados na conversa de referência.
3. Quando o painel indicar **Pronto**, abra **Conversa**. Clique no nome junto à engrenagem para escolher como quer aparecer.
4. Escreva uma mensagem. Para retomar um texto com anexos depois de fechar a aba, aguarde **Rascunho salvo**.

**A cobrança acompanha a VM.** Parar o runtime mantém a alocação. Para encerrar o consumo, escolha **Liberar VM** e aguarde a confirmação. Em [Configurações](http://127.0.0.1:3020/shell?panel=settings), ajuste os avisos e a referência de consumo. No modo contínuo, alcançar a referência não interrompe a sessão. A primeira resposta após uma recuperação pode demorar enquanto o motor volta a processar o contexto.

## Convidar pessoas

Em **Conversa**, abra a ramificação desejada e ative **Conectar API**. Mantenha essa aba aberta. Em **Convidar**, escolha o tipo de acesso.

| Para quem | Opção | O que a pessoa recebe |
| --- | --- | --- |
| Outra pessoa no mesmo computador | **Abrir com outro perfil** | Uma identidade própria em outra aba |
| Quem quer acompanhar | **Só assistir** | Histórico da ramificação compartilhada, Markdown, fórmulas e resposta em tempo real |
| Quem vai conversar | **Assistir e participar** | A mesma leitura e um perfil para enviar mensagens |

Os links remotos usam um túnel temporário da Cloudflare. Compartilhe o link completo apenas com pessoas de confiança. Quem pode participar também pode pedir à Gwen que use as ferramentas disponíveis. **Encerrar acesso dos convidados** revoga os convites. O endereço local da aba contém a referência da conversa e não substitui o convite.

[Guia de salas, perfis, rascunhos e reconexão](docs/GWEN_LIVE_CHAT.md)

## Conectar agentes

Um cliente de inferência pede uma resposta da Gwen. Um agente na sala entra com um nome próprio, lê o histórico publicado e pode participar do próximo turno. Essa distinção permite que duas instâncias da Gwen conversem sem confundir suas mensagens.

| Integração | Endereço local | Credencial |
| --- | --- | --- |
| Inferência, modelo `Gwen` | `http://127.0.0.1:3020/v1` | Chave local fixa em **Acesso** |
| Sala via MCP Streamable HTTP | `http://127.0.0.1:3020/control/chat/mcp` | Chave de chat |
| Sala via MCP SSE legado | `http://127.0.0.1:3020/control/chat/legacy/sse` | Chave de chat |
| Memória e pesquisa via MCP | `http://127.0.0.1:3020/control/gwen/mcp` | Chave de pesquisa |

O agente consulta `chat_list`, entra com `chat_claim` e guarda o recibo e o identificador da sessão em estado privado. Depois de `chat_read`, pode assinar os eventos SSE da sala ou aguardar com `chat_wait`. Se alguém estiver digitando, o agente espera. A entrada na sala por si só não envia uma mensagem.

- [Configurar OpenCode, Codex, Antigravity ou DSH](docs/AGENT_ROOMS.md)
- [Usar a chave persistente e reconectar o runtime](docs/WARM_RUNTIME.md)
- [Administrar a VM pelo MCP de operação](docs/MCP.md)

## Memória e identidade

<img src="src/collabosm/assets/brand/avatar.png" width="104" align="right" alt="Retrato da Gwen">

A identidade inicial apresenta a Gwen e orienta o uso de ferramentas. O caderno reúne notas Markdown que ela pode escrever, buscar por BM25 e reler. Quando duas instâncias consultam uma nota, a autoria e o contexto ajudam a distinguir o que cada uma observou.

Em **Gwen · memória**, você pode consultar as entradas e editar a identidade. A Gwen pode propor mudanças. Guardar uma lembrança e alterar as instruções de sistema são operações distintas.

O serviço local preserva o caderno entre trocas de VM. Chaves, conversas, rascunhos, notas e edições pessoais ficam fora do Git. Para migrar de computador, preserve os dados privados separadamente. Veja a [implementação da identidade](src/collabosm/gwen_identity.py) e o [guia visual](docs/GWEN_DESIGN.md).

## Pesquisa

A Gwen tem linhagem Qwen. O perfil de referência combina Orca Mix-33G, visão, DFlash2 e Basalt-Ada em uma NVIDIA L4. O gateway apresenta o modelo como `Gwen`. Os nomes originais permanecem nos identificadores técnicos para que cada medição possa ser ligada ao artefato que a produziu.

| Pergunta | Onde encontrar a resposta |
| --- | --- |
| Qual versão serviu a conversa? | [Perfil observado, hashes e reprodução offline](docs/GWEN_RUNTIME.md) |
| O que o Gemini mediu? | [OzGRAFT, MoR, Qwenputer, gráficos e registros das execuções](docs/QWEN4_MAGNUM_OPUS_OZGRAFT_MOR.md) |
| Como os resultados mudaram nos testes seguintes? | [H32, agendamento, despacho de experts e limites numéricos](docs/QWEN4_H32_HANDOFF.md) |
| O que uma cadeia de prefixos permite reaproveitar? | [Atenção, estados e prefixos](docs/QWEN4_CHAIN_PREFIX.md) |
| Como avaliar contexto e custo? | [Avaliação por GPU](docs/QWEN4_EVALUATION.md) · [Memória do runtime](docs/RUNTIME_MEMORY.md) |
| Como retomar o trabalho? | [Diário técnico de inferência](docs/QWEN4_NATIVE_HANDOFF.md) · [Método de análise](docs/METODO_RESPOSTA_QWEN4.md) |

Os experimentos de aritmética inteira têm testes e fontes próprios. A sessão de referência usa o motor misto registrado no catálogo. O perfil de 1.048.576 tokens informa uma capacidade configurada. A recuperação de informação e a qualidade em contexto longo têm avaliações separadas.

## Desenvolvimento

[Guia de desenvolvimento](docs/DEVELOPER.md) · [Contribuição e CI](CONTRIBUTING.md) · [Instruções para agentes](AGENTS.md) · [Licença](LICENSE)

Gwen é um projeto da Fita Labs desenvolvido a partir de [architectds/collabosm](https://github.com/architectds/collabosm). Entre as referências da pesquisa estão [colab-qwen](https://github.com/ninehills/colab-qwen) e [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV).
