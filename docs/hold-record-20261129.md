# HOLD record — 2026-11-29

Verified with `gh pr view` on `scottjoyner/lms`. All four PRs below are **OPEN, unmerged, with 0 independent reviews**. This record is documentation only: it does not lift, bypass, or alter any HOLD, and no model loads or benchmarks were run.

| PR | State / draft | Head | HOLD type |
| --- | --- | --- | --- |
| [#52](https://github.com/scottjoyner/lms/pull/52) | OPEN / draft | `e17751f` | Strict RAM HOLD (physical 64 GiB + headroom) |
| [#19](https://github.com/scottjoyner/lms/pull/19) | OPEN / draft | `840b92d` | Draft, unmerged, no deployment / model load |
| [#33](https://github.com/scottjoyner/lms/pull/33) | OPEN / **not** draft | `6309518` | Physical NO-GO / release HOLD (despite draft-style language) |
| [#30](https://github.com/scottjoyner/lms/pull/30) | OPEN / draft | `a04c9bb` | Research-only draft, stacked, no merge/deploy |

## #52 — strict RAM HOLD

Gating language (PR body): "This does not justify killing 1236, clearing swap, starting IQ3_S or changing production routing. The mandatory independent gating remains physical 64 GiB RAM acceptance, >=8 GiB headroom, independent memory-stability verification, and operator-approved isolated inference maintenance window." Also: "Keep draft and request independent review before merging; no deployment implied." Owner comment (2026-10-22): "64 GiB hardware upgrade and ≥8 GiB available RAM plus independently approved maintenance window remain pending"; memory values are "descriptive only" and root-level unattributed shmem is not proven to be a leak.

Owner must, before lifting: install/accept physical 64 GiB RAM on Joyner's R9700; demonstrate ≥8 GiB `MemAvailable` headroom; obtain independent memory-stability verification; obtain an operator-approved isolated inference maintenance window; and secure independent review. Until then: no IQ3_S admission, swap clearing, process 1236 termination, or routing change.

## #19 — draft-only scoring repair

Gating language: "Research-only; not the graph safety patch in draft PR #16, not a model admission gate. Keep draft, unmerged, no deployment, no model load or production graph mutations. Pending independent review and exact-head CI." The 167,242-token reconciliation is "a derived offline reconciliation, not a new model run, nor a signed production runtime identity"; the original benchmark report "remains immutable".

Owner must, before lifting: obtain independent review and exact-head CI; preserve the original report and suite fingerprint unchanged; and keep the change out of model admission, model loading, and production graph mutation.

## #33 — canary integrity hardening, physical NO-GO

Gating language: PR body says "DRAFT / no merge or rollout" and "Still draft/NO-GO"; owner comments repeatedly record `NO_GO_PHYSICAL_RELEASE_PENDING_INDEPENDENT_APPROVAL` and "Code-green does not authorize physical promotion or merge". Current head has 5/5 hosted Actions success, but 0 independent reviews. Remaining gates include "independent security/operator review; approved stable/candidate runtime identity and sandboxed wrappers; independent signer/allowed-signers custody; off-host monotonic witness; approved out-of-band rollback; independently witnessed signed physical 30-minute soak/recovery; non-admitted profile import." EXP-053 inference remains HOLD. Note: GitHub currently reports the PR as **not** a draft; its substantive HOLD language is unchanged.

Owner must, before lifting: record an independent reviewer's APPROVE with file-specific reasoning (not author self-approval); establish independent signer/allowed-signers custody; provide a monotonic off-host anti-rollback checkpoint; approve exact stable/candidate runtime/loadout and safe rollback ownership; complete an independently witnessed signed 30-minute physical soak with verified recovery; and confirm exact-head CI success. No live canary, model serving, profile admission, or EXP-053 forwards in the meantime.

## #30 — EXP-052 MiniCPM research

Gating language: "Draft/no merge/deploy/production access/model updates/arXiv." It "stack[s] on EXP-051 draft PR #29, which itself stacks on draft PR #27." Qualifiers: text-only inputs (no images/native chat templates), not calibrated comparisons, and synthetic authored topics — "Three-model task is saturated and has no power to rank real semantic QA understanding."

Owner must, before lifting: resolve the #27 → #29 → #30 stack in order, obtain independent review and exact-head CI, and keep the work out of production access, model updates, and arXiv publication; treat results as non-ranking descriptive evidence.

## Lifting rule

None of these HOLDs is lifted by local tests, hashes, CI green, or unsigned owner receipts. A HOLD may be lifted only by the named independent/physical conditions above, recorded on the PR by an authorized owner; this document does not authorize any merge, deployment, RAM upgrade action, model load, or physical canary.
