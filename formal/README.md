# Formal checks

Hand-written models of the optimized scheduler paths, not of the Python source itself.
`tests/unit/test_fast_paths.py` ties the real code to the same definitions.

| File | Covers |
|---|---|
| `Verify.lean` | Pre-keyed HMAC, block slicing, running loads, `started_since`, latency prediction, one-pass ranking, prefix lookup |
| `tla/SnapshotCache.tla` | Running loads and cached snapshots always equal a full recount |
| `tla/PumpEligibility.tla` | `pump` never reserves from a stale eligibility list or oversubscribes a replica |
| `tla/PrefixLru.tla` | The missing-first-block shortcut never changes a lookup, even after eviction |

Limits: Lean uses integers, so floating-point rounding is not covered. TLA+ explores every
state of small configurations only (up to 3 leases and 3 replicas).

## Running

Checked with Lean 4.37.1 (no Mathlib) and TLC from TLA+ tools 1.7.4.

```bash
lean formal/Verify.lean

cd formal/tla
tlc() { java -cp /path/to/tla2tools.jar tlc2.TLC -workers auto -config "$1.cfg" "$2"; }
tlc SnapshotCache_one MCSnapshotCache
tlc SnapshotCache_two MCSnapshotCache
tlc PumpEligibility PumpEligibility
tlc PrefixLru MCPrefixLru
```

The `*_broken.cfg` files switch on a deliberate bug and must report a violated invariant.
