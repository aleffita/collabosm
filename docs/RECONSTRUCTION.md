# Arquitetura e evolução do collabosm

O Control Plane roda no WSL e usa o Colab para alocar a GPU. A interface, a API
compatível com OpenAI e o MCP usam o mesmo estado local. Consulte o
[guia de desenvolvimento](DEVELOPER.md) para localizar os pontos de entrada.

## Ciclo de vida

| Recurso | Transições e evidência |
| --- | --- |
| Alocação | `colab new --gpu …` gera a identidade. O Control Plane persiste sessão e endpoint antes do upload. Reconectar reconcilia o mesmo endpoint. Liberar aguarda a ausência no Colab para fechar o ledger. |
| Runtime | Payloads são comparados por SHA-256 e publicados por staging. O bootstrap usa lock e identidade de configuração. Parar ou reaplicar o runtime mantém a VM e os arquivos baixados. Falha preserva a VM por padrão. |
| Acesso local | A conexão SSH é multiplexada por alocação. A prontidão requer saúde e `/v1/models` autenticado. O gateway valida a chave local persistida e mantém a credencial do runtime na conexão interna. |
| Publicação | O túnel Cloudflare é opcional. Cada geração tem suas chaves públicas, com revogação pelo painel. As rotas de operação ficam em loopback. |
| Contabilização | O ledger integra taxas observadas por intervalo. Uma taxa agregada precisa de uma alocação ativa para ser atribuída à sessão. A conta Colab informa o saldo usado para conferir o gasto. |

Cancelar a preparação no WSL encerra o grupo local do provisionador.
O painel repassa a identidade anunciada pela CLI e seus avisos de retry durante
a solicitação. O Colab CLI controla as tentativas e o adaptador espera a
identidade aparecer no registro da CLI antes de iniciar upload.
O wizard e o MCP usam as mesmas operações de seleção, aplicação e liberação.
No navegador, a conversa permanece montada durante a navegação entre abas. No
vLLM, agendamento e lote respondem às requisições no mesmo runtime, e o pool
de contexto é compartilhado. Consulte [MCP](MCP.md) para jobs Bash e o contrato
de controle da VM.

## Distribuição e verificação

O manifesto de artefatos fixa origem, SHA-256, tamanho e compatibilidade.
O bootstrap instala releases ou artefatos importados. O Drive pode servir
como mirror por conteúdo. O workflow da [main](../CONTRIBUTING.md) valida o
código, os manifestos e a distribuição Python. Runtimes CUDA são preparados
em operações de manutenção.

Os dois perfis de referência são Orca Mix-33G e W4A16 privado. A configuração
de 1M, o tamanho do pool alocado e a entrada efetivamente processada são
medidas distintas. Os registros de execução ficam em
[Memória e runtimes](RUNTIME_MEMORY.md) e
[Avaliação do Qwen4](QWEN4_EVALUATION.md).

## Trabalho futuro

| Trabalho | Condição para entrega |
| --- | --- |
| CLIProxyAPI opcional | Fixar release e hash. Integrar o serviço ao bootstrap e validar Chat Completions, Responses, ferramentas e streaming no gateway. Reaplicar configuração preservando o endpoint local e mantendo o MCP fora da publicação. [CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI) |
| Reprodutibilidade do escalonamento | Exercitar reconciliação após reinício em cada fase de alocação e reaplicação e persistir a identidade do runtime até confirmação do novo estado. |
| Perfis e cache | Medir custos e latências por combinação real de GPU, revisão e parâmetros. Validar outras estratégias de offload e drafters com o mesmo checkpoint e protocolo antes de alterar o perfil recomendado. |
| Estimativa do wizard | Estimar duração de preparação a partir de inicializações comparáveis e mostrar a origem da taxa e a idade da observação. |

O [diagnóstico da base](https://github.com/aleffita/collabosm/blob/ad71072e27ebea53fcd7891f3fbadeaf8dc9d961/docs/RECONSTRUCTION.md)
registra os sintomas originais e os cortes da reconstrução.
