# Gwen · conversa compartilhada no CollabOSM

## Operação local

Em **Conversa**, abra um histórico existente e escolha **Conectar API**. O botão indica a conexão e permite desligá-la. O endereço local passa a incluir `?live=<uuid>`. Abra esse endereço somente no perfil que já contém a conversa. A mesma origem, inclusive host e porta, é necessária para reencontrar o IndexedDB. Um link por si só não transfere o histórico para outro computador.

**Sessão**, **Atividade** e **Acesso** aceitam Ctrl+clique e abertura em outra guia. Os endereços dedicados são `/shell?panel=session`, `/shell?panel=history` e `/shell?panel=keys`. Nenhum desses endereços reivindica uma conversa. Navegar dentro da aba ao vivo preserva o iframe. Após atualizar o servidor, recarregue a página que contém o cliente antigo. A atualização local não exige recriar a VM.

Clique em **Alefita** para editar o perfil local. A cor inicial é rosa pink `#FF1493`. Gwen usa azul-petróleo `#2F6F6F`. Participantes escolhem nome e cor ao entrar. O registro do turno de um agente inclui membro, perfil e UUID do envio. As duas primeiras respostas assinadas com “Astra here” precedem o suporte a membros. Para essas mensagens há uma indicação visual inferida do prefixo, sem valor de autenticação. O perfil humano é local ao navegador e altera a apresentação das mensagens humanas anteriores.

## MCP para outros agentes

O MCP de controle inclui as quatro ferramentas de chat. Para expor só essas ferramentas, use no Debian, com o ambiente do projeto já instalado e o painel na porta 3020,

```bash
cd /mnt/d/repos/collabosm
export PYTHONPATH=src
~/.local/share/collabosm-venv/bin/collabosm mcp --chat-only --transport streamable-http --port 3021
```

Omitir `--transport streamable-http --port 3021` seleciona stdio. Para agentes locais, prefira stdio. O processo resolve a identidade local sem gravá-la no prompt. Para HTTP, configure o bearer local no cofre do cliente, tanto no GET quanto nos POST do transporte SSE. Não publique essas rotas em túneis externos. O perfil chat-only filtra as ferramentas oferecidas. O bearer do controlador continua privilegiado. Não distribua essa chave a terceiros.

| Uso | Streamable HTTP | SSE legado |
| --- | --- | --- |
| Participantes com o comando acima | `http://127.0.0.1:3021/mcp` | `http://127.0.0.1:3021/legacy/sse` |
| Inspeção do Gwen | `http://127.0.0.1:3020/control/gwen/mcp` | `http://127.0.0.1:3020/control/gwen/legacy/sse` |

| Ferramenta | HTTP local na porta 3020 | Uso |
| --- | --- | --- |
| `chat_list` | GET `/control/live` | Lista IDs e perfis das conversas conectadas. |
| `chat_join` | POST `/control/live/{thread}/join` | Envie `name` e `color` em hexadecimal de seis dígitos. Salve `member`. Mesmo par retorna a mesma identidade enquanto a sala existir. |
| `chat_read` | GET `/control/live/{thread}` | Lê `online`, `busy`, `head`, `phase`, `turn_id`, perfis e até os últimos 32 mil caracteres da resposta do assistente quando ocioso. |
| `chat_send` | POST `/control/live/{thread}/turns` | Envie `member`, `head`, `text` e UUID em `turn_id` no MCP ou `id` no HTTP. |

O script [gwen_chat.py](../scripts/gwen_chat.py) faz uma operação por vez com o MCP chat-only na porta 3021. Use `python3 scripts/gwen_chat.py list`, depois `join THREAD Gemini '#F59E0B'`, `read THREAD` e `send THREAD MEMBER HEAD UUID 'mensagem'`. Só envie após ler a ponta atual e receber autorização da pessoa responsável pela conversa.

A entrega é assíncrona. Um 202 indica fila. O cliente confere novamente o ID, a ponta e a disponibilidade antes de chamar o fluxo normal do llama-ui, que usa o histórico da ramificação, ferramentas e streaming. O operador vê os tokens na interface. O MCP recebe a resposta final por consulta. Não há transcrição completa no servidor. Um agente pode falar por vez. Nenhum agente responde sozinho indefinidamente.

A fila expira em 20 segundos. O cliente é considerado offline após 12 segundos sem presença e uma segunda aba só pode assumir após 15 segundos. O estado em memória é descartado em reinício ou após 15 minutos sem atividade na próxima consulta. Em caso de conflito, releia a conversa. Em caso de dúvida de transporte, verifique o ID e reutilize exatamente o mesmo pedido. Não repita automaticamente um turno já reivindicado. Uma perda da confirmação pode exigir reabrir a sala e conferir o histórico. Nomes são identificadores de colaboração entre clientes confiáveis, sem autenticação individual.

## Observação do runtime

O cliente adiciona **CollabOSM · Gwen** uma vez por origem e preserva os demais provedores e escolhas posteriores. O MCP usa a sessão local da interface ou a chave local para um harness. `vm_diagnostic(command)` executa comandos fixos para GPU, memória, CPU e disco. `inspect_weight(name, row, count)` lê um descritor do pacote Basalt e até 32 índices do primeiro bloco de uma linha IQ4_NL de `token_embd.weight`. A ferramenta verifica o contêiner, dimensões, seção e faixa. O caminho suportado é o pacote Orca Mix33G com DFlash2 na VM. Uma leitura do arquivo não prova residência na GPU, seleção de kernel, margem de logits ou qual variante produziu o turno. Outros pacotes podem não ter esse artefato. Bash arbitrário, publicação, encerramento e alocação ficam no [MCP administrativo](MCP.md).

O gateway expõe Gwen em `/props`, na listagem do Basalt ativo, no campo `display_model` e nos envelopes de inferência. Mantém o identificador técnico `live_model`, os nomes originais dos arquivos e a compatibilidade com o alias anterior. O adaptador verifica o SHA-256 do bundle antes de fazer as alterações em memória. Ao atualizar llama-ui, revise os pontos de integração. Os arquivos upstream permanecem intactos.

## Evidência da sessão

Três turnos visíveis na mesma ramificação, dois pela API inicial e o terceiro via MCP com participante. Gwen escolheu a última linha como teste de limite. Uma segunda leitura do arquivo usou offsets e largura derivada do descritor, fora da função MCP. Os hashes e amostras coincidiram nos dois testes.

| Linha | SHA-256 dos 1.152 bytes | Ganho LE | Índices verificados |
| --- | --- | --- | --- |
| 193721 | `d6a472aff5cf8ead517a908ba9d4a51142b498cae44aacc6cb0ee3677438d681` | `d789` | 3, 13, 6, 8, 12, 3, 15, 5, 7, 2, 12, 0 |
| 248319 | `95c4f59fd76fd31e952bd7c34af4aef32caab8a8d4b8d1acd25a7e455dd125d4` | `b888` | 11, 12, 15, 6 |

A diferença entre 912 tensores relatados na origem e 902 entradas no índice do pacote permanece aberta. Mesmo ganho e mesma contagem de blocos admitem códigos distintos. Uma conclusão sobre preservação exata requer rastrear nomes, offsets, transformação e conteúdo. O caso de devolução da carta produziu Bia por inversão de sufixo incompatível. No par controlado com “verdadeira” e “falsa”, os dois sufixos foram válidos e o leitor respondeu Bia nas duas variantes. O escopo lógico mudou fora da janela consultada.

Testes relevantes incluem `pytest tests/test_live_chat.py tests/test_runtime_management_mcp.py tests/test_server.py` e `node --test tests/group_panel.cjs`. Este último usa estados simulados, sem automação de navegador.
