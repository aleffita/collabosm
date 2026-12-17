# Qwen4 · native chain and local inference handoff

**Working record, 2026-12-17 UTC.** This is the resumption point for the local installation and integer model experiments. Dates in this record use UTC. Preserve other work in the checkout. No publishing is authorized.

## Non-negotiable invariants

* One stable local client endpoint, `http://127.0.0.1:3020/v1`, and one local bearer for this user. The SSH port and the private model credential are transport details. A new VM, directory, recipe, model load, Colab session or SSH port must never change the harness key. Never commit a bearer, state directory, CLI credential, prompt, connection receipt or model pack.
* Keep the assigned L4 usable between tests. An idle preference is independent of the Colab allocation, runtime, publication, SSH forwarding, and explicit time and cost limits. Do not release a VM to restart a model. Do not restart a model to reconnect a monitor. No spurious heartbeat or synthetic inference traffic.
* Budget originally authorized for this work is **20 CU total**. The local cap is 19.8 CU with an additional elapsed-time bound of 4.83 hours on the second allocation. Verify live consumption before taking any action. First interval consumed about 6.285 CU by Colab balance. Do not reset the initial balance, spend another 20 CU, or rent a second VM on resume.
* Use the pinned Basalt-Ada profile on WSL. Preserve the exact pack digest, the model affinity of cached state and the installed binary. No Docker. The independent Lean work uses selective native compilation. No unverified proof goes into the formalization checkout.

## Recover first

1. Check `/healthz` and `/control/status` on loopback. Print only stage, operation flags, session count, elapsed hours and CU. The status object contains sensitive fields. Never paste it into a log.
2. For the live run the WSL state directory is `~/.collabosm-oz-haPVo9ZE` in Debian. It contains the billing ledger, allocation identity and SSH master receipts. This directory identifies the running controller. It must not determine the client bearer. Use the existing controller on port 3020. A fresh state directory is **not** a recovery mechanism.
3. Use the exact existing endpoint receipt and Colab's session listing. On an ambiguous result, reconcile it. Never infer the identity from a GPU name or invoke a fresh allocation as a retry. An open ledger remains open until absence is confirmed. A controller may be restarted in place only after bootstrap reconciliation and streams draining. Its shutdown leaves the VM and the bounded SSH master intact.
4. Check the last attempt in `/content/bootstrap.log`, the bootstrap PID and its start ticks, `/content/STATUS`, and the pack stage byte count. Use the established SSH transport. If it is progressing, wait. If the engine is ready, POST `/control/couple` with an empty JSON object. Re-check authenticated models and runtime configuration. Do not use a full launch as a health check.
5. Profile for this run is `l4/qwen4-35b-a3b-orca-33g-basalt`, alias `Qwen4`, context 1,048,576, cache 20,480 MiB, four running requests, DFlash2 window eight, SSH, no publication. Basalt-Ada revision `06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca`, expected pack 35,169,052,635 bytes, SHA-256 `8f7999db6cc4e21f10c2a3f8dadfce90be759dff8082f2156ba99e6a8a9f1791`. A requested profile is not evidence of an effective one.

## Discovery log

| When | Observation | Action and scope |
| --- | --- | --- |
| Dec 16–17 | The earlier run released its VM explicitly at the experiment boundary. A separate local idle policy was also enabled. | Interrupted the delegated experiment and took over. Preserve the replacement VM across experiments within budget. |
| 00:17–00:20 | L4 acquired. Hugging Face Xet reconstruction returned HTTP 429. The adapter discarded its temporary directory on failure. | Changed the large-file path to resumable Hub HTTP by default. A digest-specific private staging directory survives errors. Retain Hub auth and revision. Verify both size and SHA-256 before moving the pack. |
| 00:22–00:25 | The second attempt remained alive while the panel returned failure. The monitor read a previous failure anywhere in the appended log. SSH confirmed 9,353,297,920 bytes and a matching running process. | Flush the attempt marker before starting the child. Parse only that attempt and match status lines exactly. Preserve the running download. |
| 00:26–00:31 | The pack progressed through 16.2 and 32.5 GB on the same VM. Individual WSL invocations sometimes timed out. | Reuse a WSL shell and the existing SSH master. Never infer model or allocation failure from a WSL launch timeout. |
| 00:29 | A regression caught an explicit four-slot request losing to an inherited environment value. | Pass explicit defaults to the worker when an inherited setting might override them. Keep canonical profile equality. |
| 00:32 | The active state and the default state had distinct local credentials. | Migrate the currently accepted bearer once to user configuration. Both inference and MCP must use it. Tests must use disposable key locations. |

## Source map

* `control.py`, `config.py`, `recipes.py`, `server.py`, `cli.py`, `mcp_server.py`, `assets/control.js`, `vm/serve.sh` cover the warm preference, durable normalized profile ID, duplicate apply, active request barriers, explicit reload and time/cost checks.
* `vm/basalt_qwen4.sh`, `vm/bootstrap_ok.py`, `colab/provisioner.py` cover retry, attempt boundaries and attach. `server.py` also moves blocking control tasks off the event loop, removes full status reads from the inference path, pools HTTP connections and sends stream comments only between complete SSE events. An interrupted POST is never automatically replayed.
* Relevant regression files are `tests/test_warm_runtime.py`, `tests/test_warm_download.py`, `tests/test_warm_gateway.py`. Results and subsequent changes follow below.
* [Earlier campaign handoff](QWEN4_H32_HANDOFF.md) reconciles historical measurements and the earlier Gemini proposals. [Integer chain](QWEN4_CHAIN_PREFIX.md) tracks the proved structure and the bounded L4 implementations. Keep those claims separate from full-model accuracy, speed and weight integration.

## Mathematics and implementation boundary

A site contributes a rank-one null transvection. The observable is an ordered fold. It can include the forward and backward transports, the shared chain clock and a site-dependent stopping test. The objective is exact evolution and its geometry. There is no fitted scale in this integer recurrence. The original Basalt pack still uses floating point. A proof of a property of the recurrence cannot supply missing evidence of language quality, performance or exact equivalence to the deployed attention kernel.

The native proof staging root is `D:/convergence-probes/continuum-20261216`. The formal checkout is `D:/repos/riemann-hypothesis` on `feat/laminated-return`. Lean 4.37.0-rc1 runs with one worker and the existing mathlib checkout. The staging scripts `verify.py`, `audit.py`, `evidence.py` build selected modules, check declarations/axioms and record dependency hashes. `frame_test.py` and `walsh_test.py` exercise reference identities. The initial 36 modules have a separate audit. Extend that audit after the additional modules are checked. Keep other dirty files untouched.

Code commits already available in this checkout include `1af998c` (fold, transport and lift), `136d391` (peeling), `26daa42` (order reader) and `8c23f9b` (historical reconciliation). Preserve unrelated untracked patch sets, scripts and figures. Previous measurements of GDN prototypes, scalar controls, speculative scheduling and the reader have different denominators. Do not merge their numbers.

## Open work at this checkpoint

Persist and verify the local bearer across independent controller roots. Finish gateway tests and reconnect to the warm model. Check compiled integer execution, tool routing and native model integration separately. Rebuild or tune only where a measured deficiency makes it useful. Preserve raw measurements privately and record sanitized aggregates here. Complete the staged selective proofs and update this handoff with exact verified scope.

## Local identity and first recovery result · 00:44 UTC

The fixed bearer is now in the Debian user profile at `~/.config/collabosm/local-key`, mode 0600. It matches the key that the running service accepted before migration. A second state root resolved to it. [Operational guide](WARM_RUNTIME.md). Local inference, MCP, the panel and the local key API share that identity. The old default directory had a different value. The former `/control/key` response exposed the changing VM key. The new route always returns the local binding, even offline. No credential is in this record.

The second bootstrap finished in the original replacement allocation. Direct HTTP health returned 200 with the model loaded. Authenticated discovery on the gateway produced Qwen4. A two-token chat check succeeded in 1.642 seconds of wall time. This is a recovery observation, not a throughput comparison. A preflight and confirmed reapplication returned reuse and `already_ready` without changing the operation, VM or bearer. The controller-only reload subsequently matched the full remote process receipt digest, Linux PID start ticks, local bearer, readiness, catalog and profile again. WSL launched the installed editable checkout. The CLI SDK listed one assignment in 2.092 s in one read, after 3.55 s import. No other allocation was requested.

Targeted WSL regression suite, 106 passed. The command used the existing frozen project venv with `PYTHONPATH=src` and `python -B -m pytest -q` on `test_control`, `test_runtime_management_mcp`, `test_colab_client`, `test_server`, `test_lifecycle_credentials`, `test_recipes`, `test_local_access`, `test_warm_runtime`, `test_warm_gateway` and `test_warm_download`. Scoped Ruff, JavaScript parsing and the changed shell adapters passed. The new live probe uses only the setup previously authorized for this session. Native selective Lean checks accepted ChainMinimum, ChainJoins, ChainBasis and ChainPhase. An integrated declaration audit is still pending at this checkpoint.

## Scope checkpoint · 00:59 UTC

The [ordered fold and evidence record](QWEN4_CHAIN_PREFIX.md) now includes forward edits, endpoint recovery, adversarial walls, the threshold classification and the compiled two-site return. `tests/test_oz_chain_pair.py` passed its five deterministic tests under WSL. The signed reader matched 18,929,664 selected decisions. It saved 115.712 µs for this resident workload. The [raw aggregate rows](evidence/oz-chain-l4-2026-12-16.json) preserve the acquisition groups and hashes. They contain no model weights or user prompts.

Native Lean accepted all 64 staged modules with 794 theorem declarations and 10,358 lines. The integration audit covered all declarations, found exactly `propext`, `Classical.choice` and `Quot.sound` among their dependencies, and matched the checkout to the checked bytes. The 157 local modules in the dependency closure **include** these 64. The formal branch still requires its pre-existing local `ZCraftCore.lean` input. Its blob ID is `7bb3b17433c63fb94e072d1bdf203b45dec51eea`. Never replace the local version silently. First formal commit `3668cc0` records the bridge between arithmetic digits and continuous dissipation.

A billing inconsistency surfaced during reconnection. The controller split one assignment at 00:43:23 UTC despite reusing the live backend. The local session duration counted only the final segment. The baseline account delta continued to cover both segments. The allocation started around 00:17:27 UTC. Treat the earlier start as authoritative for the elapsed limit. Preserve both accounting entries as evidence. The application must distinguish a short server uptime from VM age.

## Controller lifetime correction · 01:01 UTC

The old stale test compared the model server's process age to the billable VM's age. Bootstrap had taken more than the ten-minute allowance. A short server uptime triggered a false split after the local controller restarted. The ledger now uses an explicit different endpoint, actual machine uptime or the stale horizon for replacement. It preserves the original endpoint until reconciliation. The journal recovers the latest uninterrupted creation time for the exact session and endpoint, stopping at release or a different assignment. The elapsed guard and the display can use this earlier time even for an already split ledger. Billing remains segmented so that no minute is charged twice.

`tests/test_warm_runtime_clock.py` covers six cases including replacement, server restart, a release barrier, identity preservation, rate integration and the legacy split. The earlier suite with this test and `test_ledger.py` passed all 116 cases under WSL. Ruff passed on all touched Python files. This checkpoint records source and test results. A later local deployment must compare the recovered clock with the persisted creation event on the same live process.

## Conversation with the model · 01:04 UTC onward

[Uma carta ao Qwen4](CARTA_AO_QWEN4.md) is the portable Portuguese document written directly to the model. The local HTML copy renders the same source, with an explicit copy action and no network resources. The user is relaying the conversation. No prompt was submitted to the backend on their behalf. A read-only status snapshot confirmed the model name, runtime version 0.7.2, loaded state, advertised context, four serving slots, dynamic vision availability and the selected revision. The window policy override was empty. These observations are specific to this instance.

Implementation work is paused at the user's request. The controller still runs the earlier local build with its stable bearer. Source `9e7ca10` corrects the clock, with the creation event independently identified as 00:17:27 UTC. The creation-based elapsed limit falls at 05:07:15 UTC. The configured account-delta limit remains separate. Preserve the user's ongoing conversation. Never treat this record as authorization to start another allocation.

The checked source group for the chain is in `riemann-hypothesis` commit `94572d4`, with the first heat bridge in `3668cc0`. The broader 64-module group matched the formal checkout, with further verified but uncommitted files there. The staged integration report is `D:/convergence-probes/continuum-20261216/check/evidence.json`. The optional later `ShellSplit` attempt is outside that group. Its staged proof failed on the upper read-clock obligation at line 52, before checking `ShellPacket`. The failure is confined to staging. Neither extension belongs in the verified counts. The next technical action after the pause is to preserve the remaining formal groups, then resolve the independent upper clock and review the remaining native integration. The model-facing letter distinguishes the three tool-routing observations from executed operations.
