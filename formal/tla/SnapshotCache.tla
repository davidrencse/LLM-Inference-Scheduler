---- MODULE SnapshotCache ----
\* Models ledger.py (reserve/progress/release/started_since) and SchedulerCore.snapshot.
EXTENDS Integers, Sequences, FiniteSets, TLC
CONSTANTS Leases, Replicas, Pre, Pred, MaxGen, MaxNow, MaxMeta, BumpOnProgress
VARIABLES gen, order, started, dead, load, seen, meta, now, cache
vars == <<gen, order, started, dead, load, seen, meta, now, cache>>
Max(a,b) == IF a > b THEN a ELSE b
RECURSIVE Sum(_,_)
Sum(f, s) == IF s = <<>> THEN 0 ELSE f[Head(s)] + Sum(f, Tail(s))
RemP == [l \in Leases |-> IF gen[l] > 0 THEN 0 ELSE Pre[l]]
RemD == [l \in Leases |-> Max(1, Pred[l] - gen[l])]
\* started_since: walk newest first and stop at the first older lease
RECURSIVE Since(_,_)
Since(s, at) == IF s = <<>> \/ started[s[Len(s)]] < at THEN 0 ELSE 1 + Since(SubSeq(s,1,Len(s)-1), at)
Basis(r) == <<load[r].ver, seen[r], meta[r]>>
\* the ORIGINAL definition: recount everything
Fresh(r) == [count |-> Len(order[r]), p |-> Sum(RemP, order[r]), d |-> Sum(RemD, order[r]),
             since |-> Cardinality({i \in 1..Len(order[r]) : started[order[r][i]] >= seen[r]}), meta |-> meta[r]]
\* what the optimised code builds on a miss
Built(r) == [count |-> load[r].count, p |-> load[r].p, d |-> load[r].d, since |-> Since(order[r], seen[r]), meta |-> meta[r]]
Live == UNION {{order[r][i] : i \in 1..Len(order[r])} : r \in Replicas}
Init == /\ gen = [l \in Leases |-> 0] /\ started = [l \in Leases |-> 0] /\ dead = {}
        /\ order = [r \in Replicas |-> <<>>] /\ now = 1
        /\ load = [r \in Replicas |-> [ver |-> 0, count |-> 0, p |-> 0, d |-> 0]]
        /\ seen = [r \in Replicas |-> 0] /\ meta = [r \in Replicas |-> 0] /\ cache = [r \in Replicas |-> <<>>]
Reserve(l, r) == /\ l \notin Live \cup dead
  /\ order' = [order EXCEPT ![r] = Append(@, l)] /\ started' = [started EXCEPT ![l] = now]
  /\ load' = [load EXCEPT ![r] = [ver |-> @.ver+1, count |-> @.count+1, p |-> @.p+RemP[l], d |-> @.d+RemD[l]]]
  /\ UNCHANGED <<gen, dead, seen, meta, now, cache>>
Progress(l, r, k) == /\ l \in {order[r][i] : i \in 1..Len(order[r])} /\ gen[l] + k <= MaxGen
  /\ LET before == Pred[l] - gen[l] IN
     load' = [load EXCEPT ![r] = [ver |-> IF BumpOnProgress THEN @.ver+1 ELSE @.ver, count |-> @.count,
                p |-> IF gen[l] = 0 THEN @.p - Pre[l] ELSE @.p, d |-> @.d + Max(1, before-k) - Max(1, before)]]
  /\ gen' = [gen EXCEPT ![l] = @ + k] /\ UNCHANGED <<order, started, dead, seen, meta, now, cache>>
Release(l, r) == /\ l \in {order[r][i] : i \in 1..Len(order[r])}
  /\ order' = [order EXCEPT ![r] = SelectSeq(@, LAMBDA x : x # l)] /\ dead' = dead \cup {l}
  /\ load' = [load EXCEPT ![r] = [ver |-> @.ver+1, count |-> @.count-1,
        p |-> IF @.count = 1 THEN 0 ELSE @.p - RemP[l], d |-> IF @.count = 1 THEN 0 ELSE @.d - RemD[l]]]
  /\ UNCHANGED <<gen, started, seen, meta, now, cache>>
Telemetry(r) == seen' = [seen EXCEPT ![r] = now] /\ UNCHANGED <<gen, order, started, dead, load, meta, now, cache>>
Meta(r) == \E m \in 0..MaxMeta : meta' = [meta EXCEPT ![r] = m] /\ UNCHANGED <<gen, order, started, dead, load, seen, now, cache>>
Tick == now < MaxNow /\ now' = now + 1 /\ UNCHANGED <<gen, order, started, dead, load, seen, meta, cache>>
Snapshot(r) == /\ IF cache[r] # <<>> /\ cache[r][1] = Basis(r) THEN cache' = cache
                  ELSE cache' = [cache EXCEPT ![r] = <<Basis(r), Built(r)>>]
               /\ UNCHANGED <<gen, order, started, dead, load, seen, meta, now>>
Next == Tick \/ \E r \in Replicas : Telemetry(r) \/ Meta(r) \/ Snapshot(r) \/ \E l \in Leases :
          Reserve(l,r) \/ Release(l,r) \/ \E k \in 1..2 : Progress(l,r,k)
Spec == Init /\ [][Next]_vars
LoadMatchesRecount == \A r \in Replicas : Built(r) = Fresh(r)
CacheHitIsFresh == \A r \in Replicas : (cache[r] # <<>> /\ cache[r][1] = Basis(r)) => cache[r][2] = Fresh(r)
====
