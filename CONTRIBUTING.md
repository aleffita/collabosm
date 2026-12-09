# Contribuição e governança

## Branches e revisão

`master` permanece a linha de produção para compatibilidade com o upstream. `develop` é
a integração. Trabalho novo parte de develop atualizado em `feature/*`, `patch/*` ou
`codex/*`; `release/*` e `hotfix/*` miram master e exigem back-merge por PR.

Não trabalhar diretamente nas branches protegidas. Não reescrever commits de terceiros.
Sincronização upstream é PR próprio. Mudanças de estado, transporte, credenciais, UI e
artefatos devem ser cortes revisáveis com migração e rollback explícitos.

Títulos e commits usam Conventional Commits. O helper `collabosm flow finish` faz push
e cria PR draft: executar somente quando push/PR estiver autorizado pelo usuário.
Merge, publicação e release precisam de autorização específica; não usar auto-merge.

Branches Codex miram develop. A branch de análise foi criada do HEAD local para preservar
o commit `da95f33`; esse HEAD já descende de origin/develop. Não mover esse commit à força.

## Checks

```bash
uv sync --frozen
uv run --frozen ruff check
uv run --frozen pytest
uv run --frozen collabosm recipes check
uv run --frozen collabosm build check-patches
uv build --no-sources
```

`checks.yml` executa em PRs, pushes das branches de trabalho/integração, tags SemVer
e merge queue. Actions são fixadas em SHA e propostas de atualização vêm do Dependabot.
O gate **Quality & Governance** só passa quando todos os jobs passam. Não renomear esse
check sem migrar o ruleset correspondente.

Não há dispatch manual, build CUDA ou publicação automática. A distribuição Python da
CI é artefato temporário de revisão. Push de tag verifica o código; não cria GitHub Release.
Compilação de runtime no GitHub foi aposentada, inclusive no helper de CLI.

## Proteção remota

A avaliação de 2026-12-09 encontrou ruleset com bloqueio de exclusão/force-push e
`Quality & Governance`, sem regra obrigatória de PR/aprovação humana.
A proposta [.github/rulesets/integration-proposed.json](.github/rulesets/integration-proposed.json)
exige PR, uma aprovação humana, resolução de discussões e checks em base atualizada.
Ela está preparada para revisão; não foi aplicada ao GitHub nesta entrega.

Definir um revisor elegível antes de ativar exigência de aprovação: o autor não aprova
o próprio PR. Confirmar que o novo gate existe no remoto antes de tornar a política
obrigatória. Nenhum arquivo versionado, por si só, configura branch protection.

## Runtimes e evidência

Consultar releases upstream e importar artefatos fixados com digest/compatibilidade.
Drive será mirror por conteúdo; nunca origem mutável de confiança.
Build customizado é operação de manutenção separada, com fonte/toolchain/patches fixados,
sem recompilar em toda sessão de inferência. O desenho está no plano R5.

Testes sem GPU usam fakes de transporte/CLI e cenários de falha. Teste pago requer
confirmação da placa, modelo, taxa e política. Registrar receipt do perfil completo,
encerrar a alocação de teste e confirmar a ausência remota.

Não promover `configured` ou `estimated` para `verified`. Mudança de modelo/runtime/flags
invalida o vínculo da medição anterior. Arquivos históricos não validam o catálogo atual.

## Documentação de PR

Descrever problema e comportamento resultante, validação executada e limites materiais.
Para estado, informar cenários de timeout/restart/cancel/stop falho. Para artefatos,
informar pin/hash/matriz e receipts. Para UI, exercitar o fluxo e verificar visualmente.
Não incluir tokens, chaves, estado de conta bruto ou resultados fictícios de GPU.

Plano de reconstrução e sequência R0–R8: [docs/RECONSTRUCTION.md](docs/RECONSTRUCTION.md).
