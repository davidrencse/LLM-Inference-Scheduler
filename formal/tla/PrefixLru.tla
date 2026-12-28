---- MODULE PrefixLru ----
\* Models PrefixIndex.learn/lookup. Keys are nodes of a prefix tree; a request's keys are a root path.
EXTENDS Integers, Sequences
CONSTANTS Paths, MaxBlocks, Ttl, MaxNow, FirstBlockLast
VARIABLES lru, now   \* lru: oldest first, <<key, time>>
Has(s, k) == \E i \in 1..Len(s) : s[i][1] = k
At(s, k) == s[CHOOSE i \in 1..Len(s) : s[i][1] = k][2]
RECURSIVE Learn(_,_,_)
Learn(s, p, t) == IF p = <<>> THEN s ELSE
  LET k == IF FirstBlockLast THEN p[Len(p)] ELSE Head(p)
      rest == IF FirstBlockLast THEN SubSeq(p,1,Len(p)-1) ELSE Tail(p)
  IN Learn(Append(SelectSeq(s, LAMBDA x : x[1] # k), <<k,t>>), rest, t)
RECURSIVE Trim(_), Expire(_,_)
Trim(s) == IF Len(s) > MaxBlocks THEN Trim(Tail(s)) ELSE s
Expire(s, t) == IF s # <<>> /\ t - s[1][2] > Ttl THEN Expire(Tail(s), t) ELSE s
Init == lru = <<>> /\ now = 0
Next == \/ now < MaxNow /\ now' = now + 1 /\ lru' = lru
        \/ \E p \in Paths : \E n \in 1..Len(p) : lru' = Expire(Trim(Learn(lru, SubSeq(p,1,n), now)), now) /\ now' = now
Spec == Init /\ [][Next]_<<lru, now>>
Usable(k) == Has(lru, k) /\ now - At(lru, k) <= Ttl
RECURSIVE BS(_,_,_)
BS(p, lo, hi) == IF lo >= hi THEN lo ELSE LET m == (lo + hi) \div 2 IN IF Usable(p[m+1]) THEN BS(p, m+1, hi) ELSE BS(p, lo, m)
Old(p) == BS(p, 0, Len(p))
New(p) == IF lru = <<>> \/ ~Has(lru, p[1]) THEN 0 ELSE BS(p, 0, Len(p))
SameAnswer == \A p \in Paths : Old(p) = New(p)
ParentHeld == \A p \in Paths : \A i \in 2..Len(p) : Usable(p[i]) => Usable(p[i-1])
====
