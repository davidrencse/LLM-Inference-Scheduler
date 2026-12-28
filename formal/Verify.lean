/-! Exact arithmetic (Int) models of the optimised code. Floats are NOT modelled. -/

/-! ## Change 1: pre-keyed HMAC.  SHA-256 is an arbitrary byte-fold plus finaliser. -/
section Hmac
variable {σ B : Type} (step : σ → B → σ) (iv : σ) (fin : σ → List B)
def absorb (s : σ) (m : List B) : σ := m.foldl step s
def shaOf (m : List B) : List B := fin (absorb step iv m)
def hmacSpec (ipad opad m : List B) : List B := shaOf step iv fin (opad ++ shaOf step iv fin (ipad ++ m))
/-- copy the saved inner/outer state, then update -/
def hmacFast (ipad opad m : List B) : List B :=
  fin (absorb step (absorb step iv opad) (fin (absorb step (absorb step iv ipad) m)))
theorem hmac_prekeyed (ipad opad m : List B) :
    hmacFast step iv fin ipad opad m = hmacSpec step iv fin ipad opad m := by
  simp [hmacFast, hmacSpec, shaOf, absorb, List.foldl_append]
end Hmac

/-- Encoding the prompt once and slicing bytes = slicing tokens and encoding each block. -/
theorem drop_enc {T B : Type} (enc : T → List B) (w : Nat) (h : ∀ t, (enc t).length = w) :
    ∀ (n : Nat) (l : List T), (l.flatMap enc).drop (w * n) = (l.drop n).flatMap enc
  | 0, l => by simp
  | n+1, [] => by simp
  | n+1, t :: l => by
    have e : w * (n+1) = (enc t).length + w * n := by rw [h, Nat.mul_succ, Nat.add_comm]
    rw [List.flatMap_cons, e, ← List.drop_drop, List.drop_left]
    simpa using drop_enc enc w h n l
theorem take_enc {T B : Type} (enc : T → List B) (w : Nat) (h : ∀ t, (enc t).length = w) :
    ∀ (n : Nat) (l : List T), (l.flatMap enc).take (w * n) = (l.take n).flatMap enc
  | 0, l => by simp
  | n+1, [] => by simp
  | n+1, t :: l => by
    have e : w * (n+1) = (enc t).length + w * n := by rw [h, Nat.mul_succ, Nat.add_comm]
    rw [List.flatMap_cons, e, List.take_length_add_append, take_enc enc w h n l]
    simp
theorem slice_enc {T B : Type} (enc : T → List B) (w : Nat) (h : ∀ t, (enc t).length = w)
    (i n : Nat) (l : List T) :
    ((l.flatMap enc).drop (w * i)).take (w * n) = ((l.drop i).take n).flatMap enc := by
  rw [drop_enc enc w h, take_enc enc w h]

/-! ## Changes 3 and 6: running totals equal a full recount, for any number of leases. -/
structure Rec where
  pre : Int
  pred : Int
  gen : Int
def remP (r : Rec) : Int := if r.gen = 0 then r.pre else 0
def remD (r : Rec) : Int := max 1 (r.pred - r.gen)
def total (f : Rec → Int) (l : List Rec) : Int := (l.map f).sum
theorem total_split (f : Rec → Int) (xs ys : List Rec) (r : Rec) :
    total f (xs ++ r :: ys) = total f xs + f r + total f ys := by
  simp [total, List.sum_append]; omega
theorem reserve_ok (f : Rec → Int) (l : List Rec) (r : Rec) : total f (l ++ [r]) = total f l + f r := by
  simp [total, List.sum_append]
theorem release_ok (f : Rec → Int) (xs ys : List Rec) (r : Rec) :
    total f (xs ++ ys) = total f (xs ++ r :: ys) - f r := by
  rw [total_split]; simp [total, List.sum_append]; omega
theorem progress_prefill (xs ys : List Rec) (r : Rec) (k : Int) (hg : 0 ≤ r.gen) (hk : 0 < k) :
    total remP (xs ++ {r with gen := r.gen + k} :: ys)
      = total remP (xs ++ r :: ys) - (if r.gen = 0 then r.pre else 0) := by
  have : r.gen + k ≠ 0 := by omega
  rw [total_split, total_split]; simp [remP, this]; omega
theorem progress_decode (xs ys : List Rec) (r : Rec) (k : Int) :
    let before := r.pred - r.gen
    let after := before - k
    total remD (xs ++ {r with gen := r.gen + k} :: ys)
      = total remD (xs ++ r :: ys) + ((if after > 1 then after else 1) - (if before > 1 then before else 1)) := by
  intro before after
  rw [total_split, total_split]; simp only [remD, before, after]; split <;> split <;> omega

/-- started_since: newest-first scan with early exit = full count, when start times are ordered. -/
def since (at_ : Int) : List Int → Nat
  | [] => 0
  | t :: ts => if t < at_ then 0 else since at_ ts + 1
theorem since_ok (at_ : Int) : ∀ l : List Int, l.Pairwise (· ≥ ·) →
    since at_ l = l.countP (fun t => decide (at_ ≤ t))
  | [], _ => rfl
  | t :: ts, h => by
    have ⟨h1, h2⟩ := List.pairwise_cons.mp h
    by_cases c : t < at_
    · have : (t :: ts).countP (fun t => decide (at_ ≤ t)) = 0 := by
        rw [List.countP_eq_zero]; intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · simp; omega
        · have := h1 x hx; simp; omega
      simp [since, c, this]
    · have c' : at_ ≤ t := by omega
      simp [since, c, c', since_ok at_ ts h2]

/-! ## Change 5: written-out prediction and single-pass ranking. -/
theorem ttft_ok (f0 f1 f2 f3 f4 f5 u p a k : Int) :
    (let base := f0 + f1*u + f2*(u*a) + f3*p + f4*a
     if a + 1 - k > 0 then base + f5*(a+1-k) else base)
    = f0*1 + f1*u + f2*(u*a) + f3*p + f4*a + f5*(max 0 (a+1-k)) := by
  by_cases h : a + 1 - k > 0
  · have : max 0 (a+1-k) = a+1-k := by omega
    simp only [h, ite_true, this, Int.mul_one]
  · have : max 0 (a+1-k) = 0 := by omega
    simp only [h, ite_false, this, Int.mul_one, Int.mul_zero, Int.add_zero]
theorem tpot_ok (t0 t1 t2 t3 u p a k : Int) :
    t0 + t1*(if a < k then a else k) + t2*p + t3*u = t0*1 + t1*(min a k) + t2*p + t3*u := by
  have : (if a < k then a else k) = min a k := by split <;> omega
  rw [this, Int.mul_one]

structure Cand where
  feas : Bool
  viol : Int
  risk : Int
  out : Int
  rot : Int
/-- strict lexicographic order on the new key (infeasible, viol-or-0, risk, outstanding, rotation) -/
def ltNew (x y : Cand) : Prop :=
  let i (c : Cand) : Int := if c.feas then 0 else 1
  let v (c : Cand) : Int := if c.feas then 0 else c.viol
  i x < i y ∨ i x = i y ∧ (v x < v y ∨ v x = v y ∧ (x.risk < y.risk ∨ x.risk = y.risk ∧
    (x.out < y.out ∨ x.out = y.out ∧ x.rot < y.rot)))
def ltFeas (x y : Cand) : Prop :=
  x.risk < y.risk ∨ x.risk = y.risk ∧ (x.out < y.out ∨ x.out = y.out ∧ x.rot < y.rot)
def ltInf (x y : Cand) : Prop := x.viol < y.viol ∨ x.viol = y.viol ∧ ltFeas x y
/-- what the original two-stage select returned -/
def OldBest (l : List Cand) (b : Cand) : Prop :=
  b ∈ l ∧ if (∃ c ∈ l, c.feas = true) then b.feas = true ∧ ∀ c ∈ l, c.feas = true → ¬ ltFeas c b
          else ∀ c ∈ l, ¬ ltInf c b
theorem rank_ok (l : List Cand) (b : Cand) (hb : b ∈ l) (hmin : ∀ c ∈ l, ¬ ltNew c b) : OldBest l b := by
  refine ⟨hb, ?_⟩
  split
  · rename_i h
    obtain ⟨c, hc, hf⟩ := h
    have bf : b.feas = true := by
      cases e : b.feas
      · exact absurd (by simp [ltNew, hf, e]) (hmin c hc)
      · rfl
    exact ⟨bf, fun d hd df hlt => hmin d hd (by simpa [ltNew, df, bf, ltFeas] using hlt)⟩
  · rename_i h
    intro c hc hlt
    have nf : ∀ d ∈ l, d.feas = false := fun d hd => by
      cases e : d.feas
      · rfl
      · exact absurd ⟨d, hd, e⟩ h
    exact hmin c hc (by simpa [ltNew, nf c hc, nf b hb, ltInf, ltFeas] using hlt)
/-- rotations are distinct per replica, so the old choice is unique: both versions agree -/
theorem old_unique (l : List Cand) (a b : Cand) (ha : OldBest l a) (hb : OldBest l b) : a.rot = b.rot := by
  obtain ⟨ma, ha⟩ := ha; obtain ⟨mb, hb⟩ := hb
  split at ha
  · rename_i h; rw [ite_eq_left h] at hb
    have h1 := ha.2 b mb hb.1; have h2 := hb.2 a ma ha.1
    simp only [ltFeas] at h1 h2; omega
  · rename_i h; rw [ite_eq_right h] at hb
    have h1 := ha b mb; have h2 := hb a ma
    simp only [ltInf, ltFeas] at h1 h2; omega

/-! ## Change 8: if block 0 is unusable, the binary search answers 0, for prompts of any length. -/
def bs (held : Nat → Bool) (lo hi : Nat) : Nat :=
  if h : lo < hi then
    let mid := (lo + hi) / 2
    if held mid then bs held (mid + 1) hi else bs held lo mid
  else lo
termination_by hi - lo
theorem bs_none (held : Nat → Bool) (h : ∀ i, held i = false) (lo hi : Nat) : bs held lo hi = lo := by
  induction hi using Nat.strongRecOn with
  | _ hi ih =>
    unfold bs; split
    · simp only [h, Bool.false_eq_true, ite_false]; exact ih _ (by omega)
    · rfl
theorem lookup_ok (held : Nat → Bool) (chain : ∀ i, held (i+1) = true → held i = true)
    (h0 : held 0 = false) (n : Nat) : bs held 0 n = 0 := by
  apply bs_none
  intro i; induction i with
  | zero => exact h0
  | succ i ih => cases e : held (i+1); rfl; rw [chain i e] at ih; exact ih

#print axioms hmac_prekeyed
#print axioms slice_enc
#print axioms reserve_ok
#print axioms release_ok
#print axioms progress_prefill
#print axioms progress_decode
#print axioms since_ok
#print axioms ttft_ok
#print axioms tpot_ok
#print axioms rank_ok
#print axioms old_unique
#print axioms lookup_ok
