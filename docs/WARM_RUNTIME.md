# Uma chave local para todo o gateway

Configure o cliente uma vez. Use o endereço `http://127.0.0.1:3020/v1`, o modelo `Qwen4` e a **Chave local fixa** em **Acesso** no [painel local](http://127.0.0.1:3020/). O servidor encaminha a chamada pelo túnel SSH e usa a credencial privada da VM apenas nesse segundo trecho.

## Identidade

No WSL, `~/.config/collabosm/local-key` pertence ao usuário da instalação. O caminho independe da pasta do projeto, de `--state-dir`, de `COLLABOSM_STATE_DIR`, da receita e da GPU. O mesmo usuário do Debian mantém a mesma chave após reiniciar o processo ou o Windows. Distribuições ou contas diferentes têm perfis próprios. A remoção do perfil, a perda do arquivo ou a reinstalação da distribuição exigem restaurar a cópia original para conservar a identidade.

Na primeira execução desta versão, o controlador importa a chave legada do estado em uso. Se ela ainda não existir, gera uma chave aleatória de 32 bytes. As execuções seguintes leem o arquivo canônico. Estados antigos podem guardar valores obsoletos. A migração preserva esses arquivos sem ativar vários segredos em paralelo. Uma inicialização concorrente publica o primeiro arquivo completo por ligação atômica. O arquivo recebe modo 0600. Um arquivo vazio ou inválido interrompe a inicialização para evitar troca silenciosa.

No ambiente WSL da instalação, `collabosm local-key` mostra o caminho. `collabosm local-key --copy` copia o valor por entrada padrão para a área de transferência. O comando mantém a chave fora dos argumentos e do terminal. Quem já usa a chave ativa pode continuar com a mesma configuração. A interface do painel também permite copiá-la.

O POST local para `/control/key` com corpo JSON vazio devolve `scope=local`, a base local e a chave fixa, inclusive sem uma VM carregada. Esta interface antes revelava a credencial interna do modelo. A aplicação local e o MCP usam a mesma fonte de identidade. O endereço público possui ciclo de vida próprio. Use o binding padrão em loopback. Status e respostas de acesso contêm segredos e devem ficar fora de logs compartilhados, commits e relatórios.

## Ciclo de vida

| Situação | Comportamento observado ou implementado |
| --- | --- |
| `keep_warm=true` | O controlador ignora somente a liberação local por inatividade. Continuam valendo a cobrança, o limite de CU, a duração máxima e a política do provedor. O controle não gera chamadas fictícias ao modelo. |
| Perfil já carregado | `confirm=true` retorna `already_ready` após comparar receita, ambiente, perfil recebido da VM, sessão, endpoint e conexão. O modelo e o cache permanecem residentes. |
| Aplicações simultâneas do mesmo perfil | A primeira chamada obtém a operação. As demais recebem `in_progress` e o identificador da mesma operação. |
| Monitor interrompido ou transporte perdido | `/control/couple` reconcilia a alocação, a saúde e o catálogo autenticado. Um perfil com recibo compatível permite retomar a inicialização. Uma conexão perdida pede reconexão. |
| Mudança real de perfil | A prévia indica o efeito. Com chamadas ativas, a troca, a parada manual e a descarga do modelo retornam `busy`. Para recarregar deliberadamente o mesmo perfil, use `force_restart=true` após a drenagem. |
| Falha no download | O adaptador Basalt usa um diretório por SHA-256. O download HTTP retomável é a opção padrão. Falhas transitórias admitem até quatro tentativas e respeitam a janela de espera do servidor. Tamanho e digest continuam obrigatórios. |
| Reinício do bootstrap | O monitor considera apenas a última tentativa. O marcador é gravado antes de lançar o processo filho. Falhas antigas ficam disponíveis para diagnóstico. |
| Falha de rede no streaming | O gateway compartilha o pool HTTP do processo, mantém comentários SSE entre eventos completos e comunica interrupção sem repetir o POST. |
| Resultado de alocação incerto | O SDK consulta as atribuições da conta. O fallback pela CLI rejeita listagens incompletas. O controlador evita redirecionar uma liberação para outro endpoint quando o nome local foi reaproveitado. |

`--keep-warm` inicializa a política de um novo estado. Em um estado existente, o valor salvo tem preferência. Para alterá-lo, use **Manter a VM alocada** no painel ou envie `{"keep_warm":true}` a `/control/preferences`. Para retomar a liberação por inatividade, use `false`. Mantenha a mesma pasta de estado ao administrar uma VM já em uso. A chave é comum, os recibos de propriedade e de cobrança pertencem ao estado.

## Validação

Em 17 de dezembro de 2026 UTC, a migração usou a chave ativa de um estado alternativo. O valor de outra pasta legada era diferente. O ensaio confirmou o mesmo segredo em um novo estado vazio e no processo local reiniciado. Na L4, os bytes do recibo de processo e os ticks de início no kernel permaneceram os mesmos durante a troca do controlador. O modelo respondeu à consulta autenticada do catálogo e ao chat. O perfil de contexto 1.048.576, cache de 20.480 MiB, quatro slots e janela oito permaneceu carregado. A reaplicação devolveu `already_ready`.

Os testes em `test_local_access.py`, `test_warm_runtime.py`, `test_warm_download.py` e `test_warm_gateway.py` exercitam migração, criação concorrente, falhas de transporte, SSE, limites e reaplicação. O histórico, as configurações, o escopo das medidas e as questões abertas estão no [registro de continuidade](QWEN4_NATIVE_HANDOFF.md).

A documentação do Hub descreve a [seleção do transporte HTTP](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hfhubdisablexet) e os [intervalos de espera indicados pelo serviço](https://huggingface.co/docs/hub/en/rate-limits). O caso medido começou com HTTP 429 do reconstrutor Xet. O download subsequente completou na mesma VM. A retomada após interrupções foi testada também com falhas controladas.
