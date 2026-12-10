# Português brasileiro e uso de ferramentas no Qwen4

O primeiro teste de idioma deve usar a revisão privada W4A16 que já serve o
Harness com visão, MTP e Engram em RAM. A captura de 2026-12-10 mostra
caracteres Han e cirílicos dentro da resposta final em português. Esse caso
estabelece a ocorrência. A comparação controlada precisa medir a frequência
e identificar quanto dela muda com a instrução de idioma, o esforço de
raciocínio, a visão e o histórico.

## Referência pública de quantização

O candidato encontrado é
[`gabxav/Qwen4-35B-A3B-Uncensored-W4A16-AutoRound`](https://huggingface.co/gabxav/Qwen4-35B-A3B-Uncensored-W4A16-AutoRound/tree/25f222408582b8eca57e1bf4f05d1a65f8f53932),
na revisão `25f222408582b8eca57e1bf4f05d1a65f8f53932`. O card descreve
AutoRound W4A16 com grupo 128 e uma calibração que inclui respostas a
prompts sintéticos em português brasileiro e um conjunto privado de
pedidos de voz. Isso ajusta a quantização às ativações da amostra. A
linhagem do checkpoint já inclui uma alteração anterior de comportamento.
Os ensaios do card usam RTX 5090 e alteram a base e a calibração, de modo
que o efeito isolado da calibração em português continua por medir.
[Card do modelo](https://huggingface.co/gabxav/Qwen4-35B-A3B-Uncensored-W4A16-AutoRound/blob/25f222408582b8eca57e1bf4f05d1a65f8f53932/README.md).

Uma comparação de quantização deve começar pelos mesmos pesos BF16,
mesma revisão, codec e método. Varie apenas a composição da calibração.
Uma comparação de ajuste de idioma deve usar um adaptador separado e
repetir os testes de visão, uso de ferramentas, MTP e recuperação de
contexto no artefato final. Preserve a configuração da torre visual e da
tabela Engram e registre as revisões antes e depois do empacotamento.

## Dados e critérios

| Objetivo | Fonte inicial | Uso |
| --- | --- | --- |
| Fluência e instruções em PT-BR | [GPT4-500k-Augmented-PTBR-Clean](https://huggingface.co/datasets/cnmoro/GPT4-500k-Augmented-PTBR-Clean), [Tucano-SFT](https://huggingface.co/datasets/TucanoBR/Tucano-SFT) | Selecionar exemplos de conversa e instruções. O primeiro conjunto provém de tradução e o segundo reúne fontes com licenças próprias. |
| Instruções verificáveis em PT-BR | [CAPITU](https://arxiv.org/abs/2603.22576) | Reservar para avaliação independente em um ou vários turnos. |
| Chamadas de ferramentas | [Glaive Function Calling v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2), [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) | Usar exemplos benignos revisados do Glaive para treinamento. Reservar BFCL para o teste de argumentos, relevância e interação em vários turnos. |
| PowerShell, WSL, Linux e macOS | [Testes do PowerShell](https://github.com/PowerShell/PowerShell/blob/master/docs/testing-guidelines/testing-guidelines.md), [Terminal-Bench](https://www.tbench.ai/), [Arquivos no WSL](https://learn.microsoft.com/en-us/windows/wsl/filesystems) | Criar casos próprios com estado inicial e efeito esperado. Fixar executor, sistema, shell, diretório de trabalho e caminhos; verificar a saída e as alterações produzidas. |
| Segurança defensiva | [LogHub](https://github.com/logpai/loghub), [NIST SP 800-61 Rev. 3](https://csrc.nist.gov/pubs/sp/800/61/r3/final) | Usar registros Windows e Linux revisados para extração e triagem. Construir respostas esperadas para classificação, contenção e validação de correções. |

O [lançamento oficial do DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1)
documenta os pesos e a destilação. O artigo relata mistura de idiomas e
uma intervenção de consistência linguística com um pequeno custo nas
métricas de raciocínio. Isso oferece uma referência experimental para
medir o efeito no Qwen4. Os casos de shell precisam usar a API e as
ferramentas da versão do Harness em uso. O processo Windows executa
PowerShell nativo, e uma tarefa que dependa do WSL precisa identificar essa
fronteira explicitamente no teste.
[Artigo do DeepSeek-R1](https://arxiv.org/html/2501.12948v1#S2.SS3.SSS2) ·
[Composição de ferramentas do Harness](https://github.com/deepseek-ai/deepseek-harness/blob/da0d9842537f4ce472691d53ad9467eaa5a0b0a8/packages/bundle/base/README.md).

## Ordem de avaliação

1. Parear os mesmos pedidos com e sem instrução explícita de PT-BR, na mesma
   revisão, temperatura e esforço de raciocínio. Incluir texto, imagem,
   retorno de ferramenta e continuidade após compactação. Pontuar mistura
   de idiomas na resposta final por inspeção de escrita e revisão de
   fluência. Manter nomes, comandos, caminhos e citações como referências.
2. Verificar ações em diretórios descartáveis com resultados esperados.
   Cobrir seleção correta do shell, caminhos com espaços e acentos,
   separação host/WSL, resposta após acesso negado e continuidade depois de
   uma chamada de subagente.
3. Avaliar qualquer candidato com o mesmo conjunto reservado e os mesmos
   testes da L4. Medir TTFT, decode, acertos de cache, visão, MTP e
   recuperação em contexto longo antes de promover o artefato.
   Registrar origem e licenças no recibo do perfil.
