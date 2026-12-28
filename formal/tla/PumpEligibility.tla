---- MODULE PumpEligibility ----
\* Models SchedulerCore.pump: `eligible` outlives a loop pass, select() re-runs fits once per tenant per pass.
EXTENDS Integers, Sequences, FiniteSets
CONSTANTS Tenants, Replicas, Cap, N, Refresh
VARIABLES q, used, memo, scanned, pc, item, trueSet
vars == <<q, used, memo, scanned, pc, item, trueSet>>
None == <<>>
Items == Tenants \X (1..N)
Need(i) == IF i[2] % 2 = 0 THEN 2 ELSE 1
Elig(i) == {r \in Replicas : used[r] + Need(i) <= Cap}
Init == /\ q = [t \in Tenants |-> [i \in 1..N |-> <<t,i>>]] /\ used \in [Replicas -> 0..Cap]
        /\ memo = [i \in Items |-> None] /\ scanned = {} /\ pc = "select" /\ item = None /\ trueSet = {}
\* fits(head) on a tenant not yet in this pass's fit_cache
Scan(t) == /\ pc = "select" /\ t \notin scanned /\ q[t] # <<>>
           /\ LET h == Head(q[t]) IN memo' = IF Refresh \/ memo[h] = None THEN [memo EXCEPT ![h] = <<Elig(h)>>] ELSE memo
           /\ scanned' = scanned \cup {t} /\ UNCHANGED <<q, used, pc, item, trueSet>>
\* select returns any scanned head that fits (DRR credit order abstracted to nondeterminism)
Pick(t) == /\ pc = "select" /\ t \in scanned /\ q[t] # <<>> /\ memo[Head(q[t])][1] # {}
           /\ item' = Head(q[t]) /\ trueSet' = Elig(Head(q[t])) /\ pc' = "reserve" /\ UNCHANGED <<q, used, memo, scanned>>
Reserve == /\ pc = "reserve" /\ \E r \in memo[item][1] : used' = [used EXCEPT ![r] = @ + Need(item)]
           /\ q' = [q EXCEPT ![item[1]] = Tail(@)] /\ pc' = "select" /\ scanned' = {} /\ UNCHANGED <<memo, item, trueSet>>
\* pump returns; events free capacity; the next pump starts with an empty dict
NewPump == /\ pc = "select" /\ memo' = [i \in Items |-> None] /\ scanned' = {}
           /\ \E r \in Replicas : used' = [used EXCEPT ![r] = 0] /\ UNCHANGED <<q, pc, item, trueSet>>
Next == Reserve \/ NewPump \/ \E t \in Tenants : Scan(t) \/ Pick(t)
Spec == Init /\ [][Next]_vars
ReservesFreshList == pc = "reserve" => memo[item][1] = trueSet
NeverOversubscribed == \A r \in Replicas : used[r] <= Cap
====
