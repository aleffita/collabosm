# Contribuição

## Branches

`main` é o trunk do fork. Atualize a cópia local com `git switch main` e
`git pull --ff-only`. Crie uma branch curta para cada mudança e abra a PR para
`main`. Use Conventional Commits. Faça sincronizações com o upstream em PR própria.

`collabosm flow start` parte da `main` local. `collabosm flow finish` publica a
branch e abre uma PR draft. Faça push, merge ou release quando autorizado.
O ruleset do fork exige PR, discussões resolvidas e **Quality & Governance** com
a base atualizada. Depois do merge, volte para `main` e atualize com fast-forward.

## Validação

```bash
uv sync --frozen
uv run --frozen ruff check
uv run --frozen pytest
uv run --frozen collabosm recipes check
uv run --frozen collabosm build check-patches
node --check src/collabosm/assets/control.js
for script in src/collabosm/vm/*.sh; do bash -n "$script"; done
uv build --no-sources
```

A CI roda em PRs para `main`, pushes em `main`, tags SemVer e merge queue.
Use a PR para registrar o comportamento alterado, validação executada e limitações
que afetam uso ou operação. Para runtime, inclua o perfil efetivo e os recibos
relevantes. O workflow valida a distribuição Python e mantém os builds CUDA fora
da CI. Consulte o [guia de desenvolvimento](docs/DEVELOPER.md) para executar o
produto e os testes locais.
