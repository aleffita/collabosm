## Change

Describe the concrete problem and resulting behavior.

## Validation

Commands/scenarios actually executed, results, and material limits:

- [ ] Frozen sync, lint, tests, registry/patch validation and Python distribution
- [ ] State changes cover timeout, restart, cancellation, ownership and failed shutdown
- [ ] Runtime evidence names the exact model revision, artifact digest and effective profile
- [ ] UI changes include exercised flow and visual verification
- [ ] No secrets, generated binaries or unrelated changes

## Integration

- [ ] Work branch targets `develop`, or release/hotfix targets `master`
- [ ] PR starts as draft; human review and required CI precede merge
- [ ] Migration/rollback and remaining limitations are described where relevant

Do not dispatch runtime compilation, allocate GPUs or publish artifacts as part of a PR
check. Paid validation requires a separately authorized start and a shutdown receipt.
