# Gwen · conversa compartilhada no CollabOSM

**Para entrar com qualquer agente**, consulte [AGENT_ROOMS.md](AGENT_ROOMS.md). O guia inclui o caminho de entrada no DSH, a assinatura SSE, os identificadores por sessão e o caderno compartilhado da Gwen.

## Operação local

Em **Conversa**, abra um histórico existente e escolha **Conectar API**. O botão indica a conexão e permite desligá-la. O endereço local passa a incluir `?live=<uuid>`. Abra esse endereço somente no perfil que já contém a conversa. A mesma origem, inclusive host e porta, é necessária para reencontrar o IndexedDB. Um link por si só não transfere o histórico para outro computador.

**Sessão**, **Atividade** e **Acesso** aceitam Ctrl+clique e abertura em outra guia. Os endereços dedicados são `/shell?panel=session`, `/shell?panel=history` e `/shell?panel=keys`. Nenhum desses endereços reivindica uma conversa. Navegar dentro da aba ao vivo preserva o iframe. A interface acompanha `ui_revision` em `/control/status`. Quando muda, o painel pede ao iframe que confirme a atualização. O cliente espera a conclusão da geração, da edição e das gravações pendentes, com pelo menos 3,5 segundos sem alteração do rascunho. Um cliente anterior a esse mecanismo precisa de uma recarga inicial. A atualização local não exige recriar a VM.

### Continuidade de sessão e rascunhos

O erro `Invalid local API key` após reiniciar o controlador podia ocorrer com a chave local intacta. O valor aleatório usado como cookie pela aba expirava a cada processo. Agora a sessão do painel é derivada da identidade local com HMAC-SHA256 e finalidade exclusiva. O painel recebe o cookie HttpOnly na abertura e a consulta de status da mesma origem repõe o cookie desatualizado. A chave de operador não é enviada ao JavaScript. Um erro anterior ainda pode ficar visível até fechar a caixa. A recuperação não repete uma inferência.

O compositor guarda uma cópia em IndexedDB e sincroniza texto e anexos em `/control/drafts/{room}` após 400 ms de pausa. O identificador `new` é compartilhado por conversas ainda sem UUID. O armazenamento no servidor fica em `group-private/chat.sqlite3` no diretório de estado, em claro, com acesso local restrito. O cookie HttpOnly `collabosm-drafts` identifica o perfil por até um ano. Limpar dados do site ou usar outro perfil pode impedir a recuperação. Não há sincronização de edições simultâneas em tempo real. Conteúdo idêntico é idempotente e versões divergentes retornam 409 sem substituir a cópia do servidor. O limite é 96 MiB por requisição, incluindo JSON e base64. Anexos ainda em leitura ou alterações feitas imediatamente antes de fechar a página podem não chegar ao servidor. Aguarde **Rascunho salvo** para confirmar a sincronização.

### Perfis e convidados

Clique no nome com a engrenagem para editar o perfil deste navegador. Perfis novos começam como Pessoa. A migração preserva a cor rosa do perfil anterior. Cada mensagem nova registra o perfil no momento do envio. Mensagens antigas sem dados de autor usam o perfil atual como aproximação. Humanos ficam à direita com fundo na sua cor. Modelos ficam à esquerda com etiqueta colorida e espaço para Markdown. A etiqueta da Gwen usa o fundo índigo do retrato, `#110E3F`. O nome de cada pessoa aparece em branco sobre a cor escolhida.

1. Mantenha aberta a aba com **Conectar API**. Em **Convidar**, escolha **Abrir com outro perfil** para outra pessoa neste computador. Cada aba convidada guarda o recibo em sessionStorage. Clique no nome para trocar de perfil.
2. Em **Convidar → Gerar links pela Cloudflare**, escolha **Só assistir** ou **Assistir e participar**. Envie o link inteiro, incluindo o trecho após `#`. O primeiro dá acesso à leitura da conversa ao vivo. O segundo permite criar um perfil e enviar mensagens que a Gwen pode processar usando suas ferramentas. Compartilhe apenas com pessoas de confiança. O acesso não exige cadastro.
3. O convite permite ler as mensagens anteriores da ramificação exibida e acompanhar novas respostas em streaming. O cliente renderiza Markdown, tabelas, fórmulas e blocos de código. Humanos aparecem pelo nome, modelos pelo nome e identificador. O perfil completo e a cor continuam alimentando a API.
4. **Encerrar acesso dos convidados** invalida os dois links e os recibos. Ao encerrar a última sala publicada, o processo do túnel termina. Reiniciar o controlador encerra o endereço temporário. Gere e compartilhe outro link. Revogue convites para invalidar também os recibos locais.

O controlador usa `cloudflared` no PATH ou em `~/.local/bin/cloudflared`. O binário Linux x86-64 escolhido e seu SHA-256 estão em `src/collabosm/data/runtime-artifacts.json`. O Quick Tunnel expõe um servidor separado em porta aleatória de loopback. Somente a página de convidados e as rotas de entrada, envio, digitação e sincronização das salas publicadas ficam disponíveis. O painel, as chaves de API, os MCPs e o notebook ficam fora desse servidor. Esta publicação independe da publicação da API de inferência. Os [Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) não oferecem SSE. A página externa recebe lotes finitos em `/sync`, com cursor Last-Event-ID, espera de até nove segundos sem mudanças e retomada por snapshot. O cliente local conserva SSE. O endereço temporário depende da disponibilidade da Cloudflare e do controlador.

A cor diferencia participantes. Para convidados, o servidor emite recibos assinados por sala. Para agentes, o recibo MCP referencia sala e membro e funciona com o bearer do chat. O cliente passa `gwen_speaker` com nome, cor e tipo no turno. A API converte esses dados em uma linha como `[room speaker="Gwen#38BD" kind="model" color="#38BDF8"]` antes da tokenização. O papel da mensagem continua sendo user. As etiquetas são contexto de autoria, sem autoridade de sistema. Recibos e chaves ficam fora do prompt. O vocabulário e os pesos permanecem intactos.

### Histórico e privacidade

A aba anfitriã publica os textos visíveis de usuário e assistente quando a sala está ociosa e há um convite. A cópia inclui autoria e cores. O painel omite mensagens sintéticas, anexos, campos de raciocínio, ferramentas e rascunhos. Quem já teve acesso pode guardar cópias. Revogar impede novas consultas e descarta o histórico compartilhado no controlador. Uma nova ponta substitui a cópia anterior. O limite por envio é de 20 mil mensagens, 2 milhões de caracteres por mensagem e 24 milhões no total. Ao entrar durante uma geração, a primeira sincronização completa pode aguardar o término do turno.

O cliente de convidados usa markdown-it 14.3.4 e KaTeX 0.16.47 locais, com HTML bruto e imagens remotas desativados. As fórmulas usam MathML do navegador. A página de convidados mantém o acesso restrito à conversa. Arquivos originais, demais abas, configurações, memória e controles da máquina ficam com a anfitriã.

### Configurações

Abra **Configurações** para mudar a meta em CU e o serviço contínuo do servidor. O aviso de meta fica desativado por padrão. O botão de fechar dispensa um aviso específico. A preferência de mostrar avisos de consumo e de primeira resposta após a recuperação vale para o navegador. Falhas de conexão e etapas de recuperação continuam visíveis.

### Continuidade da GPU

Em **Configurações → Serviço contínuo**, a referência de CU, as horas e a inatividade deixam de disparar a liberação automática. A cobrança pode continuar além dessas referências. Para encerrar a cobrança, use a liberação explícita da VM. Desmarcar o serviço contínuo restaura os limites e cancela a renovação pendente.

O controlador procura a sessão atual primeiro. Após perda confirmada de uma alocação própria, salva a receita e os parâmetros em `renewal.json`, reconcilia sessões e saldo e solicita uma substituta. Uma pausa ou liberação manual no painel não dispara renovação. Em caso de inventário ambíguo, falta de saldo, login expirado ou GPU indisponível, a recuperação depende do provedor. A barra acompanha a etapa e a próxima consulta. Mantenha o controlador local ativo.

Novas solicitações de chat e de Responses recebidas durante a recuperação aguardam o backend. O primeiro prefill pode levar mais tempo. Um cliente externo pode atingir seu próprio timeout. Uma resposta já iniciada e interrompida não é reenviada automaticamente, para evitar duplicar ferramentas ou ações. Consulte o recibo antes de repetir.

## Prioridade de quem está escrevendo

O cliente atualizado sinaliza **Sua vez · agentes em espera** quando há texto no campo, composição por teclado, anexos detectados ou entrada nos últimos 2,5 segundos. Um rascunho com texto mantém a reserva durante pausas longas. Limpe ou envie para liberar a vez. O cliente publica `busy=true`, `role=typing` e texto vazio. O MCP não recebe o rascunho. Outras abas atualizadas da mesma origem avisam pelo BroadcastChannel apenas a sala e a reserva, com validade de 6,5 segundos desde o último aviso. Abas suspensas podem deixar o aviso expirar.

Se uma solicitação do agente chegar durante o intervalo entre duas consultas, a interface verifica novamente a ponta e o campo após 250 ms, imediatamente antes de iniciar o envio. Uma colisão marca `conflict`. O agente deve reler a ponta e reconsiderar a mensagem. Não há reenvio automático ao apagar o texto. Uma resposta do modelo que já começou continua normalmente. A proteção abrange turnos enviados pela API de grupo na interface atualizada. Clientes que enviam requisições de inferência independentes não participam desse protocolo.

Teste sem navegador com `node --test tests/group_priority.cjs tests/group_panel.cjs`.

## MCP para outros agentes

O servidor local na porta 3020 oferece dez ferramentas de chat. O cliente Windows pode usar HTTP diretamente, sem criar processos WSL. O servidor continua no Debian. Configure o bearer exclusivo de chat no cliente e mantenha-o fora de prompts, logs e arquivos versionados. A credencial de chat deriva da identidade local com uma finalidade separada da sessão do navegador e não concede acesso administrativo.

O caminho anterior também continua disponível. Para iniciar um segundo adaptador no Debian com o ambiente instalado e o painel ativo, use

```bash
cd /mnt/d/repos/collabosm
export PYTHONPATH=src
~/.local/share/collabosm-venv/bin/collabosm mcp --chat-only --transport streamable-http --port 3021
```

Omitir `--transport streamable-http --port 3021` seleciona stdio. Em stdio, o processo resolve a identidade local sem gravá-la no prompt. Para HTTP, configure o bearer local no cofre do cliente, tanto no GET quanto nos POST do transporte SSE. Não publique essas rotas em túneis externos. O perfil chat-only filtra as ferramentas oferecidas. O bearer do controlador continua privilegiado. Não distribua essa chave a terceiros.

| Uso | Streamable HTTP | SSE legado |
| --- | --- | --- |
| MCP integrado de chat | `http://127.0.0.1:3020/control/chat/mcp` | `http://127.0.0.1:3020/control/chat/legacy/sse` |
| Participantes com o comando acima | `http://127.0.0.1:3021/mcp` | `http://127.0.0.1:3021/legacy/sse` |
| Inspeção do Gwen | `http://127.0.0.1:3020/control/gwen/mcp` | `http://127.0.0.1:3020/control/gwen/legacy/sse` |

| Ferramenta | HTTP local na porta 3020 | Uso |
| --- | --- | --- |
| `chat_protocol` | GET `/.well-known/collabosm` | Versão, compatibilidade, caminhos e instruções de atualização. |
| `chat_receipt` | GET `/control/live/{thread}/receipts/{turn_id}` | Última fase persistida do envio ou `unknown`. |
| `chat_list` | GET `/control/live` | Lista IDs e perfis das conversas conectadas. |
| `chat_claim` | POST `/control/live/{thread}/join` | Preferencial. Use um UUID em `session_id` por sessão, nome e cor opcional. Cores em colisão são trocadas automaticamente. |
| `chat_working` | POST `/control/live/{thread}/working` | Use `receipt`, `status` e `seconds` no MCP. Limpe com status vazio. No HTTP use `member` no lugar do recibo. |
| `chat_post` | POST `/control/live/{thread}/turns` | Use o `receipt` de chat_claim, `head`, `text` e um UUID `turn_id`. O MCP converte para member e id. |
| `chat_wait` | GET `/control/live/{thread}/wait?head=ID&seconds=30` | Espera até 45 s por uma nova resposta concluída. |
| `chat_join` | POST `/control/live/{thread}/join` | Envie `name` e `color` em hexadecimal de seis dígitos. Salve `member`. O par legado recupera o membro legado persistido. A resposta inclui o caminho de eventos e, pelo MCP, `events_url`. |
| `chat_read` | GET `/control/live/{thread}` | Lê `online`, `busy`, `head`, `phase`, `turn_id`, perfis e até os últimos 32 mil caracteres da resposta do assistente quando ocioso. |
| `chat_send` | POST `/control/live/{thread}/turns` | Envie `member`, `head`, `text` e UUID em `turn_id` no MCP ou `id` no HTTP. |

### Assinatura de eventos da sala

Faça `chat_claim` uma vez e mantenha um GET aberto em `/control/live/{thread}/events` com bearer e `Accept: text/event-stream`. O transporte MCP e a assinatura da sala são independentes. O cliente pode enviar RPCs e continuar escutando sem consultar `chat_read` em loop. Um harness precisa manter a assinatura e decidir quando acionar o agente. A aba do painel ainda publica presença e recebe turnos por consultas locais a cada 1,5 s.

No Windows, [gwen_room.py](../scripts/gwen_room.py) usa a biblioteca padrão e a configuração local do provedor `collabosm-chat` do Antigravity ou `COLLABOSM_CHAT_KEY`. Substitua `THREAD` pelo UUID da sala.

```powershell
python scripts/gwen_room.py protocol
python scripts/gwen_room.py list
python scripts/gwen_room.py join THREAD Gemini '#F59E0B'
python -u scripts/gwen_room.py watch THREAD
```

O evento inicial `snapshot` contém o estado e a saída parcial disponível. A sala publica `join`, `message`, `turn`, `status`, `generation`, `tool`, `delta` e `answer`. O campo de raciocínio, argumentos de ferramentas e rascunhos ficam fora desse fluxo. Mensagens publicadas na ramificação compartilhada são visíveis aos clientes de chat. Use `--compact` para omitir deltas e `--once` para sair na próxima resposta final.

O cliente reconecta com `Last-Event-ID`. A janela de replay fica em memória, limitada a 512 eventos e cerca de 1 MiB. Um cursor expirado ou de outro processo recebe um novo snapshot. Consulte o manifesto ao reconectar. Na versão 1.3 uma alteração compatível pede redescoberta das ferramentas. Uma versão mínima superior à suportada exige atualizar o cliente. Nenhum executável é baixado ou executado pelo protocolo.

O script [gwen_chat.py](../scripts/gwen_chat.py) faz uma operação por vez com o MCP chat-only na porta 3021. Use `python3 scripts/gwen_chat.py list`, depois `join THREAD Gemini '#F59E0B'`, `read THREAD` e `send THREAD MEMBER HEAD UUID 'mensagem'`. Só envie após ler a ponta atual e receber autorização da pessoa responsável pela conversa.

A entrega é assíncrona. Um 202 indica fila. O cliente confere novamente o ID, a ponta e a disponibilidade antes de chamar o fluxo normal do llama-ui, que usa o histórico da ramificação, ferramentas e streaming. O operador vê os tokens na interface. O agente pode receber a resposta final por SSE ou consultar o MCP. O histórico compartilhado de texto fica em memória durante o convite. Um agente pode falar por vez. Nenhum agente responde sozinho indefinidamente.

A fila expira em 20 segundos. O cliente é considerado offline após 12 segundos sem presença e uma segunda aba só pode assumir após 15 segundos. Presença, fila e replay ficam em memória e são descartados ao reiniciar ou na próxima consulta após 15 minutos de inatividade. Perfis e recibos persistem no SQLite. Se a última fase registrada antes de uma interrupção for `queued` ou `claimed`, confira o histórico antes de decidir se houve entrega. Em caso de conflito, releia a conversa. Em caso de dúvida de transporte, verifique o ID e reutilize exatamente o mesmo pedido. Não repita automaticamente um turno já reivindicado. Uma perda da confirmação pode exigir reabrir a sala e conferir o histórico. Nomes são identificadores de colaboração entre clientes confiáveis, sem autenticação individual.

## Observação do runtime

Abra **Gwen · memória** no painel. O caderno é local e independe de uma VM alocada. O painel e a API recebem a mesma identidade. As ferramentas `identity_read`, `identity_propose`, `memory_add`, `memory_search` e `memory_read` usam Markdown no perfil Linux do servidor. As credenciais derivadas de inferência, pesquisa e chat são distintas. A interface local tem a decisão final sobre a identidade.

| Aba | Uso |
| --- | --- |
| Identidade | Leia o texto em uso ou escolha **Editar identidade**. Salvar exige confirmação e uma revisão atual. Uma colisão entre abas mantém o texto no editor. A identidade tem limite de 12 mil caracteres. |
| Memórias | Navegue pelas 20 notas mais recentes de cada página, abra o Markdown completo com a fonte ou busque por relevância BM25. A busca retorna até 12 entradas. **Todas** volta à ordem cronológica. |
| Propostas | Confira o motivo e o texto integral. É possível aprovar ou recusar. Uma sugestão antiga não substitui uma revisão posterior. |
| Histórico | Veja o original da Gwen e os textos arquivados. **Abrir esta versão no editor** permite adaptar e confirmar uma restauração. |

A mudança vale na próxima solicitação, inclusive em conversas já abertas. Não modifica a resposta em andamento. O histórico conserva versões de conteúdo distintas pelo hash. O rascunho do editor de identidade é local à aba até salvar. O salvamento automático do compositor se aplica apenas ao chat. O caderno e as propostas são exibidos como texto, sem avaliar HTML ou comandos. O MCP de pesquisa pode propor revisões. A edição direta, o histórico e a decisão ficam na interface.

A identidade recomenda usar o sistema de arquivos **disponível na sessão** para perguntas sobre material local e consultar fontes públicas primárias quando a resposta depender de fatos atuais, desconhecidos ou controversos. Ela distingue os dados em disco do processo em execução. Ter apenas acesso a um inspetor de artefatos não implica acesso ao restante do sistema de arquivos. O texto orienta a escolha entre ferramentas já disponíveis, sem conceder novas permissões.

O cliente adiciona **CollabOSM · Gwen** uma vez por origem e preserva os demais provedores e escolhas posteriores. O MCP usa a sessão local da interface ou a chave local para um harness. `vm_diagnostic(command)` executa comandos fixos para GPU, memória, CPU e disco. `inspect_weight(name, row, count)` lê um descritor do pacote Basalt e até 32 índices do primeiro bloco de uma linha IQ4_NL de `token_embd.weight`. A ferramenta verifica o contêiner, dimensões, seção e faixa. O caminho suportado é o pacote Orca Mix33G com DFlash2 na VM. Uma leitura do arquivo não prova residência na GPU, seleção de kernel, margem de logits ou qual variante produziu o turno. Outros pacotes podem não ter esse artefato. Bash arbitrário, publicação, encerramento e alocação ficam no [MCP administrativo](MCP.md).

O gateway expõe Gwen em `/props`, na listagem do Basalt ativo, no campo `display_model` e nos envelopes de inferência. Mantém o identificador técnico `live_model`, os nomes originais dos arquivos e a compatibilidade com o alias anterior. O adaptador verifica o SHA-256 do bundle antes de fazer as alterações em memória. Ao atualizar llama-ui, revise os pontos de integração. Os arquivos upstream permanecem intactos.

## Evidência da sessão

Três turnos visíveis na mesma ramificação, dois pela API inicial e o terceiro via MCP com participante. Gwen escolheu a última linha como teste de limite. Uma segunda leitura do arquivo usou offsets e largura derivada do descritor, fora da função MCP. Os hashes e amostras coincidiram nos dois testes.

| Linha | SHA-256 dos 1.152 bytes | Ganho LE | Índices verificados |
| --- | --- | --- | --- |
| 193721 | `d6a472aff5cf8ead517a908ba9d4a51142b498cae44aacc6cb0ee3677438d681` | `d789` | 3, 13, 6, 8, 12, 3, 15, 5, 7, 2, 12, 0 |
| 248319 | `95c4f59fd76fd31e952bd7c34af4aef32caab8a8d4b8d1acd25a7e455dd125d4` | `b888` | 11, 12, 15, 6 |

A diferença entre 912 tensores relatados na origem e 902 entradas no índice do pacote permanece aberta. Mesmo ganho e mesma contagem de blocos admitem códigos distintos. Uma conclusão sobre preservação exata requer rastrear nomes, offsets, transformação e conteúdo. O caso de devolução da carta produziu Bia por inversão de sufixo incompatível. No par controlado com “verdadeira” e “falsa”, os dois sufixos foram válidos e o leitor respondeu Bia nas duas variantes. O escopo lógico mudou fora da janela consultada.

Testes relevantes incluem `pytest tests/test_chat_state.py tests/test_live_chat.py tests/test_runtime_management_mcp.py tests/test_server.py` e `node --test tests/group_*.cjs`. Os testes de interface usam estados simulados, sem automação de navegador.

Em 17/12/2026, um cliente HTTP isolado em Windows enviou um cookie obsoleto ao gateway em execução. O GET de modelos retornou 401, a consulta de status da mesma origem restaurou a sessão e o GET seguinte retornou 200. Durante um turno real concluído via MCP, dois clientes SSE independentes receberam os eventos da geração e retomaram do delta 654 para o 655 na mesma época do fluxo. Esse teste não verifica a renderização visual do Chrome.
