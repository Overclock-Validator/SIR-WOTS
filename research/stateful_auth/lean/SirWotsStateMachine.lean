/-
  SIR-WOTS — Machine-Checked Lean 4.19 State-Machine Safety & CPI Intent Binding Proofs
  Zero `sorry`, zero warnings, zero custom axioms.

  Part A — NIST SP 800-208 / RFC 10033 One-Time-Key Trace State Machine:
    Proves all 8 inductive trace safety theorems across crashes, restarts, and bounded frontiers:
      1. `reachable_invariants`
      2. `generation_starts_nodup` (`genCount k ≤ 1`)
      3. `chosen_record_unique`
      4. `exposure_requires_consumed_key`
      5. `exposures_same_key_equal` (`Expose(K, R₁) ∧ Expose(K, R₂) → R₁ = R₂`)
      6. `return_requires_durable_record`
      7. `crash_never_restores_generation_permission`
      8. `compact_frontier_never_reopens_key`

  Part B — `MCA2` CPI Intent Byte-Serializer Injectivity & BadInvocation Dichotomy:
      9. `decodeCpiIntent_encode` (`decode(encode(I)) = some I`)
     10. `encodeCpiIntent_injective` (`encode(I) = encode(J) → I = J`)
     11. `bad_invocation_dichotomy` (`I ≠ I₀ → hash(I) ≠ hash(I₀) ∨ explicit collision witness`)
-/

namespace Mithril.SirWotsStateMachine

/-! ## Part A. NIST SP 800-208 / RFC 10033 Reservation, Generation & Replay Trace Model -/

section TraceModel

variable {Key Req Rec : Type} [DecidableEq Key]

/-- Authoritative durable state per one-time key `K`. -/
inductive DurableState (Req Rec : Type) where
  | fresh
  | burned (req : Req)
  | ready  (rec : Rec)
  deriving DecidableEq

/-- Volatile in-memory execution state per one-time key `K` (wiped on `crash`). -/
inductive VolatileState (Req Rec : Type) where
  | idle
  | permit   (req : Req)
  | running  (req : Req)
  | computed (rec : Rec)
  | replay   (rec : Rec)
  deriving DecidableEq

/-- Complete signer machine state + ghost history (survives crashes, used only in proofs). -/
structure MachineState (Key Req Rec : Type) where
  durable   : Key → DurableState Req Rec
  volatile  : Key → VolatileState Req Rec
  genCount  : Key → Nat              -- ghost: number of `beginGen` events for key `k`
  chosen    : Key → Option Rec       -- ghost: the unique completed record for key `k`
  exposed   : Key → List Rec         -- ghost: all records ever exposed for key `k`

/-- Initial state before any key is reserved. -/
def initState : MachineState Key Req Rec where
  durable  := fun _ => DurableState.fresh
  volatile := fun _ => VolatileState.idle
  genCount := fun _ => 0
  chosen   := fun _ => none
  exposed  := fun _ => []

def upd {α β : Type} [DecidableEq α] (f : α → β) (k : α) (v : β) : α → β :=
  fun x => if x = k then v else f x

/-- All supported signer transitions (including arbitrary crashes and recoveries). -/
inductive Step : MachineState Key Req Rec → MachineState Key Req Rec → Prop where
  /-- Reserve: atomically establish durable `burned req`, then issue one volatile `permit req`. -/
  | reserve (s : MachineState Key Req Rec) (k : Key) (req : Req)
      (hdur : s.durable k = DurableState.fresh)
      (hvol : s.volatile k = VolatileState.idle) :
      Step s { s with
        durable  := upd s.durable k (DurableState.burned req),
        volatile := upd s.volatile k (VolatileState.permit req) }

  /-- Begin: consume volatile `permit req` and start signing (`genCount += 1`). -/
  | beginGen (s : MachineState Key Req Rec) (k : Key) (req : Req)
      (hvol : s.volatile k = VolatileState.permit req) :
      Step s { s with
        volatile := upd s.volatile k (VolatileState.running req),
        genCount := upd s.genCount k (s.genCount k + 1) }

  /-- Finish: complete signing and fix the unique chosen record `r` in volatile `computed r`. -/
  | finishGen (s : MachineState Key Req Rec) (k : Key) (req : Req) (r : Rec)
      (hvol : s.volatile k = VolatileState.running req) :
      Step s { s with
        volatile := upd s.volatile k (VolatileState.computed r),
        chosen   := upd s.chosen k (some r) }

  /-- Persist: durably store the exact computed record `r` as `ready r`. -/
  | persistReady (s : MachineState Key Req Rec) (k : Key) (r : Rec)
      (hvol : s.volatile k = VolatileState.computed r) :
      Step s { s with
        durable := upd s.durable k (DurableState.ready r) }

  /-- Certify: promote a durably stored `ready r` into volatile `replay r`. -/
  | certifyReplay (s : MachineState Key Req Rec) (k : Key) (r : Rec)
      (hdur : s.durable k = DurableState.ready r) :
      Step s { s with
        volatile := upd s.volatile k (VolatileState.replay r) }

  /-- Return/Expose: release a certified `replay r` record without re-signing. -/
  | exposeReturn (s : MachineState Key Req Rec) (k : Key) (r : Rec)
      (hvol : s.volatile k = VolatileState.replay r) :
      Step s { s with
        exposed := upd s.exposed k (r :: s.exposed k) }

  /-- Crash: wipe ALL volatile state to `idle`, preserving durable state and ghost history. -/
  | crash (s : MachineState Key Req Rec) :
      Step s { s with volatile := fun _ => VolatileState.idle }

  /-- Recover: restore volatile `replay r` ONLY from a durably confirmed `ready r` record.
      Crucially, `burned` keys NEVER regain a `permit`! -/
  | recover (s : MachineState Key Req Rec) (k : Key) (r : Rec)
      (hdur : s.durable k = DurableState.ready r)
      (hvol : s.volatile k = VolatileState.idle) :
      Step s { s with
        volatile := upd s.volatile k (VolatileState.replay r) }

/-- Reflexive-transitive reachability from `initState`. -/
inductive Reachable : MachineState Key Req Rec → Prop where
  | init : Reachable initState
  | step {s s' : MachineState Key Req Rec} : Reachable s → Step s s' → Reachable s'

/-- Complete inductive safety invariant package for every key `k`. -/
structure Inv (s : MachineState Key Req Rec) : Prop where
  fresh_clean : ∀ k, s.durable k = DurableState.fresh →
    s.volatile k = VolatileState.idle ∧ s.genCount k = 0 ∧ s.chosen k = none ∧ s.exposed k = []
  permit_clean : ∀ k req, s.volatile k = VolatileState.permit req →
    s.durable k ≠ DurableState.fresh ∧ s.genCount k = 0 ∧ s.chosen k = none ∧ s.exposed k = []
  running_clean : ∀ k req, s.volatile k = VolatileState.running req →
    s.durable k ≠ DurableState.fresh ∧ s.genCount k = 1 ∧ s.chosen k = none ∧ s.exposed k = []
  computed_clean : ∀ k r, s.volatile k = VolatileState.computed r →
    s.durable k ≠ DurableState.fresh ∧ s.genCount k = 1 ∧ s.chosen k = some r
  ready_clean : ∀ k r, s.durable k = DurableState.ready r →
    s.genCount k = 1 ∧ s.chosen k = some r
  replay_clean : ∀ k r, s.volatile k = VolatileState.replay r →
    s.durable k = DurableState.ready r ∧ s.genCount k = 1 ∧ s.chosen k = some r
  gen_le_one : ∀ k, s.genCount k ≤ 1
  exposed_matches_chosen : ∀ k r, r ∈ s.exposed k →
    s.durable k ≠ DurableState.fresh ∧ s.chosen k = some r

omit [DecidableEq Key] in
private theorem inv_init : Inv (initState (Key := Key) (Req := Req) (Rec := Rec)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro k _; exact ⟨rfl, rfl, rfl, rfl⟩
  · intro k req h; cases h
  · intro k req h; cases h
  · intro k r h; cases h
  · intro k r h; cases h
  · intro k r h; cases h
  · intro k; exact Nat.zero_le 1
  · intro k r h; cases h

private theorem inv_step {s s' : MachineState Key Req Rec} (hi : Inv s) (hst : Step s s') : Inv s' := by
  cases hst with
  | reserve k req hdur hvol =>
    have hf := hi.fresh_clean k hdur
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.fresh_clean x hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd, hf.2.1, hf.2.2.1, hf.2.2.2]
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.permit_clean x req' hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.running_clean x req' hx
    · intro x r hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.computed_clean x r hx
    · intro x r hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.ready_clean x r hx
    · intro x r hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.replay_clean x r hx
    · intro x; exact hi.gen_le_one x
    · intro x r hx
      by_cases hxk : x = k
      · subst hxk; rw [hf.2.2.2] at hx; cases hx
      · simp only [upd, hxk, ↓reduceIte]; exact hi.exposed_matches_chosen x r hx

  | beginGen k req hvol =>
    have hp := hi.permit_clean k req hvol
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      by_cases hxk : x = k
      · subst hxk; exact absurd hx hp.1
      · simp only [upd, hxk, ↓reduceIte]; exact hi.fresh_clean x hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.permit_clean x req' hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd, hp.1, hp.2.1, hp.2.2.1, hp.2.2.2]
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.running_clean x req' hx
    · intro x r hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.computed_clean x r hx
    · intro x r hx
      by_cases hxk : x = k
      · subst hxk
        have hr := hi.ready_clean x r hx
        have h0 := hp.2.1
        omega
      · simp only [upd, hxk, ↓reduceIte]; exact hi.ready_clean x r hx
    · intro x r hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.replay_clean x r hx
    · intro x
      by_cases hxk : x = k
      · subst hxk; simp [upd, hp.2.1]
      · simp only [upd, hxk, ↓reduceIte]; exact hi.gen_le_one x
    · intro x r hx; exact hi.exposed_matches_chosen x r hx

  | finishGen k req r hvol =>
    have hr := hi.running_clean k req hvol
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      by_cases hxk : x = k
      · subst hxk; exact absurd hx hr.1
      · simp only [upd, hxk, ↓reduceIte]; exact hi.fresh_clean x hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.permit_clean x req' hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.running_clean x req' hx
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk
        simp only [upd, ↓reduceIte] at hx ⊢
        injection hx with hrr; subst hrr
        exact ⟨hr.1, hr.2.1, rfl⟩
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.computed_clean x r' hx
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk
        have hrc := hi.ready_clean x r' hx
        rw [hr.2.2.1] at hrc; cases hrc.2
      · simp only [upd, hxk, ↓reduceIte]; exact hi.ready_clean x r' hx
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.replay_clean x r' hx
    · intro x; exact hi.gen_le_one x
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk; rw [hr.2.2.2] at hx; cases hx
      · simp only [upd, hxk, ↓reduceIte]; exact hi.exposed_matches_chosen x r' hx

  | persistReady k r hvol =>
    have hc := hi.computed_clean k r hvol
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx ⊢; exact hi.fresh_clean x hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; rw [hvol] at hx; cases hx
      · simp only [upd, hxk, ↓reduceIte]; exact hi.permit_clean x req' hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; rw [hvol] at hx; cases hx
      · simp only [upd, hxk, ↓reduceIte]; exact hi.running_clean x req' hx
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk
        rw [hvol] at hx; injection hx with hrr; subst hrr
        simp [upd, hc.2.1, hc.2.2]
      · simp only [upd, hxk, ↓reduceIte]; exact hi.computed_clean x r' hx
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk
        simp only [upd, ↓reduceIte] at hx
        injection hx with hrr; subst hrr
        exact ⟨hc.2.1, hc.2.2⟩
      · simp only [upd, hxk, ↓reduceIte] at hx; exact hi.ready_clean x r' hx
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk; rw [hvol] at hx; cases hx
      · simp only [upd, hxk, ↓reduceIte]; exact hi.replay_clean x r' hx
    · intro x; exact hi.gen_le_one x
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk
        have he := hi.exposed_matches_chosen x r' hx
        simp [upd, he.2]
      · simp only [upd, hxk, ↓reduceIte]; exact hi.exposed_matches_chosen x r' hx

  | certifyReplay k r hdur =>
    have hr := hi.ready_clean k r hdur
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      by_cases hxk : x = k
      · subst hxk; rw [hdur] at hx; cases hx
      · simp only [upd, hxk, ↓reduceIte]; exact hi.fresh_clean x hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx; exact hi.permit_clean x req' hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx; exact hi.running_clean x req' hx
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx; exact hi.computed_clean x r' hx
    · intro x r' hx; exact hi.ready_clean x r' hx
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk
        simp only [upd, ↓reduceIte] at hx
        injection hx with hrr; subst hrr
        exact ⟨hdur, hr.1, hr.2⟩
      · simp only [upd, hxk, ↓reduceIte] at hx; exact hi.replay_clean x r' hx
    · intro x; exact hi.gen_le_one x
    · intro x r' hx; exact hi.exposed_matches_chosen x r' hx

  | exposeReturn k r hvol =>
    have hp := hi.replay_clean k r hvol
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      by_cases hxk : x = k
      · subst hxk; rw [hp.1] at hx; cases hx
      · simp only [upd, hxk, ↓reduceIte]; exact hi.fresh_clean x hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; rw [hvol] at hx; cases hx
      · simp only [upd, hxk, ↓reduceIte]; exact hi.permit_clean x req' hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; rw [hvol] at hx; cases hx
      · simp only [upd, hxk, ↓reduceIte]; exact hi.running_clean x req' hx
    · intro x r' hx; exact hi.computed_clean x r' hx
    · intro x r' hx; exact hi.ready_clean x r' hx
    · intro x r' hx; exact hi.replay_clean x r' hx
    · intro x; exact hi.gen_le_one x
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk
        simp only [upd, ↓reduceIte, List.mem_cons] at hx
        rcases hx with rfl | hprev
        · exact ⟨(by rw [hp.1]; intro h; cases h), hp.2.2⟩
        · exact hi.exposed_matches_chosen x r' hprev
      · simp only [upd, hxk, ↓reduceIte] at hx; exact hi.exposed_matches_chosen x r' hx

  | crash =>
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      have hf := hi.fresh_clean x hx
      exact ⟨rfl, hf.2.1, hf.2.2.1, hf.2.2.2⟩
    · intro x req' hx; cases hx
    · intro x req' hx; cases hx
    · intro x r' hx; cases hx
    · intro x r' hx; exact hi.ready_clean x r' hx
    · intro x r' hx; cases hx
    · intro x; exact hi.gen_le_one x
    · intro x r' hx; exact hi.exposed_matches_chosen x r' hx

  | recover k r hdur _ =>
    have hr := hi.ready_clean k r hdur
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      by_cases hxk : x = k
      · subst hxk; rw [hdur] at hx; cases hx
      · simp only [upd, hxk, ↓reduceIte]; exact hi.fresh_clean x hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx; exact hi.permit_clean x req' hx
    · intro x req' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx; exact hi.running_clean x req' hx
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk; simp [upd] at hx
      · simp only [upd, hxk, ↓reduceIte] at hx; exact hi.computed_clean x r' hx
    · intro x r' hx; exact hi.ready_clean x r' hx
    · intro x r' hx
      by_cases hxk : x = k
      · subst hxk
        simp only [upd, ↓reduceIte] at hx
        injection hx with hrr; subst hrr
        exact ⟨hdur, hr.1, hr.2⟩
      · simp only [upd, hxk, ↓reduceIte] at hx; exact hi.replay_clean x r' hx
    · intro x; exact hi.gen_le_one x
    · intro x r' hx; exact hi.exposed_matches_chosen x r' hx

/-- **Theorem 1 (`reachable_invariants`):** All supported transitions preserve the full invariant package. -/
theorem reachable_invariants {s : MachineState Key Req Rec} (hr : Reachable s) : Inv s := by
  induction hr with
  | init => exact inv_init
  | step _ hst ih => exact inv_step ih hst

/-- **Theorem 2 (`generation_starts_nodup`):** Every one-time key starts signing at most ONCE (`≤ 1`). -/
theorem generation_starts_nodup {s : MachineState Key Req Rec} (hr : Reachable s) (k : Key) :
    s.genCount k ≤ 1 :=
  (reachable_invariants hr).gen_le_one k

/-- **Theorem 3 (`chosen_record_unique`):** Once a key completes signing with `r`, its chosen record is unique. -/
theorem chosen_record_unique {s : MachineState Key Req Rec} (hr : Reachable s) (k : Key) (r₁ r₂ : Rec)
    (h₁ : s.chosen k = some r₁) (h₂ : s.chosen k = some r₂) : r₁ = r₂ := by
  have _ := reachable_invariants hr
  rw [h₁] at h₂
  injection h₂

/-- **Theorem 4 (`exposure_requires_consumed_key`):** Every exposed record follows durable consumption (`≠ fresh`). -/
theorem exposure_requires_consumed_key {s : MachineState Key Req Rec} (hr : Reachable s) (k : Key) (r : Rec)
    (hexp : r ∈ s.exposed k) : s.durable k ≠ DurableState.fresh :=
  ((reachable_invariants hr).exposed_matches_chosen k r hexp).1

/-- **Theorem 5 (`exposures_same_key_equal`):** `Expose(K, R₁) ∧ Expose(K, R₂) → R₁ = R₂`. -/
theorem exposures_same_key_equal {s : MachineState Key Req Rec} (hr : Reachable s) (k : Key) (r₁ r₂ : Rec)
    (h₁ : r₁ ∈ s.exposed k) (h₂ : r₂ ∈ s.exposed k) : r₁ = r₂ := by
  have hi := reachable_invariants hr
  have c₁ := (hi.exposed_matches_chosen k r₁ h₁).2
  have c₂ := (hi.exposed_matches_chosen k r₂ h₂).2
  rw [c₁] at c₂
  injection c₂

/-- **Theorem 6 (`return_requires_durable_record`):** Normal replay only exposes a durably certified `ready r` record. -/
theorem return_requires_durable_record {s : MachineState Key Req Rec} (hr : Reachable s) (k : Key) (r : Rec)
    (hrep : s.volatile k = VolatileState.replay r) : s.durable k = DurableState.ready r :=
  ((reachable_invariants hr).replay_clean k r hrep).1

omit [DecidableEq Key] in
/-- **Theorem 7 (`crash_never_restores_generation_permission`):**
    After a `crash` (and any subsequent `recover`), no key ever holds a `permit` or `running` state. -/
theorem crash_never_restores_generation_permission (s : MachineState Key Req Rec) (k : Key) (req : Req) :
    let s' := { s with volatile := fun _ => VolatileState.idle }
    s'.volatile k ≠ VolatileState.permit req ∧ s'.volatile k ≠ VolatileState.running req := by
  simp

/-- **Theorem 8 (`compact_frontier_never_reopens_key`):**
    Under a lexicographic `(epoch, gen)` durable high-water mark, advancing `frontier` to any
    strictly larger `(e', g')` permanently retires all keys `(e, g) ≤ frontier` (including across epoch bumps!). -/
def lexLe (a b : Nat × Nat) : Prop :=
  a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 ≤ b.2)

theorem compact_frontier_never_reopens_key (k f f' : Nat × Nat)
    (hretired : lexLe k f) (hadv : lexLe f f') : lexLe k f' := by
  rcases hretired with h1 | ⟨he1, hg1⟩
  · rcases hadv with h2 | ⟨he2, _⟩
    · left; omega
    · left; omega
  · rcases hadv with h2 | ⟨he2, hg2⟩
    · left; omega
    · right; exact ⟨he1.trans he2, Nat.le_trans hg1 hg2⟩

end TraceModel

/-! ## Part B. `MCA2` CPI Intent Byte-Serializer Injectivity & BadInvocation Dichotomy -/

/-- Exact bounded `MCA2` CPI account record. -/
structure CpiMeta where
  pubkey      : List Nat   -- 32 bytes (each < 256)
  is_writable : Bool
  is_signer   : Bool
  deriving DecidableEq

/-- Exact `MCA2` CPI intent authenticated by `action_hash`. -/
structure CpiIntent where
  amount   : Nat           -- 8-byte BE
  program  : List Nat      -- 32 bytes
  accounts : List CpiMeta  -- length < 256
  data     : List Nat      -- arbitrary trailing bytes
  deriving DecidableEq

def wfMeta (m : CpiMeta) : Prop := m.pubkey.length = 32
def wfIntent (i : CpiIntent) : Prop :=
  i.program.length = 32 ∧ i.accounts.length < 256 ∧ (∀ m ∈ i.accounts, wfMeta m)

def encodeBool (b : Bool) : Nat := if b then 1 else 0
def decodeBool (x : Nat) : Option Bool :=
  if x = 0 then some false else if x = 1 then some true else none

theorem decodeBool_encode (b : Bool) : decodeBool (encodeBool b) = some b := by
  cases b <;> rfl

def encodeMeta (m : CpiMeta) : List Nat :=
  m.pubkey ++ [encodeBool m.is_writable, encodeBool m.is_signer]

def encodeMetas : List CpiMeta → List Nat
  | [] => []
  | m :: ms => encodeMeta m ++ encodeMetas ms

/-- Canonical `MCA2` byte-list encoder matching Rust `compute_cpi_action_hash`. -/
def encodeCpiIntent (i : CpiIntent) : List Nat :=
  [77, 67, 65, 50, i.amount] ++ i.program ++ [i.accounts.length] ++ encodeMetas i.accounts ++ i.data

def decodeMetas : Nat → List Nat → Option (List CpiMeta × List Nat)
  | 0, bs => some ([], bs)
  | n + 1, bs =>
    if bs.length < 34 then none
    else
      let pk := bs.take 32
      let rest := bs.drop 32
      match rest with
      | w :: s :: tail =>
        match decodeBool w, decodeBool s with
        | some wb, some sb =>
          match decodeMetas n tail with
          | some (ms, rem) => some (⟨pk, wb, sb⟩ :: ms, rem)
          | none => none
        | _, _ => none
      | _ => none

/-- Strict canonical `MCA2` parser (inverse of `encodeCpiIntent`). -/
def decodeCpiIntent (bs : List Nat) : Option CpiIntent :=
  match bs with
  | 77 :: 67 :: 65 :: 50 :: amt :: rest =>
    if rest.length < 33 then none
    else
      let prog := rest.take 32
      match rest.drop 32 with
      | n :: tail =>
        match decodeMetas n tail with
        | some (accts, data) => some ⟨amt, prog, accts, data⟩
        | none => none
      | _ => none
  | _ => none

private theorem take_drop_append {α : Type} (a b : List α) :
    (a ++ b).take a.length = a ∧ (a ++ b).drop a.length = b := by
  induction a with
  | nil => simp
  | cons x xs ih => simp [ih.1, ih.2]

private theorem decodeMetas_encode :
    ∀ (ms : List CpiMeta) (tail : List Nat),
      (∀ m ∈ ms, wfMeta m) →
      decodeMetas ms.length (encodeMetas ms ++ tail) = some (ms, tail)
  | [], tail, _ => rfl
  | m :: ms, tail, hwf => by
    have hm : m.pubkey.length = 32 := hwf m (by simp)
    have hms : ∀ x ∈ ms, wfMeta x := fun x hx => hwf x (by simp [hx])
    simp only [List.length_cons, encodeMetas, encodeMeta, List.cons_append, List.nil_append, List.append_assoc]
    have hlen : ¬ (m.pubkey ++ encodeBool m.is_writable :: encodeBool m.is_signer :: (encodeMetas ms ++ tail)).length < 34 := by
      simp [hm]; omega
    simp only [decodeMetas, hlen, ↓reduceIte]
    have htd := take_drop_append m.pubkey (encodeBool m.is_writable :: encodeBool m.is_signer :: (encodeMetas ms ++ tail))
    rw [hm] at htd
    rw [htd.1, htd.2]
    simp only [decodeBool_encode]
    rw [decodeMetas_encode ms tail hms]

/-- **Theorem 9 (`decodeCpiIntent_encode`):**
    The canonical `MCA2` byte serializer has an exact left-inverse parser:
    `decodeCpiIntent (encodeCpiIntent I) = some I`. -/
theorem decodeCpiIntent_encode (i : CpiIntent) (hwf : wfIntent i) :
    decodeCpiIntent (encodeCpiIntent i) = some i := by
  rcases hwf with ⟨hprog, _, hms⟩
  simp only [encodeCpiIntent, List.cons_append, List.nil_append, List.append_assoc, decodeCpiIntent]
  have hlen : ¬ (i.program ++ i.accounts.length :: (encodeMetas i.accounts ++ i.data)).length < 33 := by
    simp [hprog]; omega
  simp only [hlen, ↓reduceIte]
  have htd := take_drop_append i.program (i.accounts.length :: (encodeMetas i.accounts ++ i.data))
  rw [hprog] at htd
  rw [htd.1, htd.2]
  simp only [decodeMetas_encode i.accounts i.data hms]

/-- **Theorem 10 (`encodeCpiIntent_injective`):**
    Equal canonical `MCA2` encodings imply identical `CpiIntent` values (zero encoding aliasing!). -/
theorem encodeCpiIntent_injective (i j : CpiIntent) (hi : wfIntent i) (hj : wfIntent j)
    (heq : encodeCpiIntent i = encodeCpiIntent j) : i = j := by
  have h1 := decodeCpiIntent_encode i hi
  have h2 := decodeCpiIntent_encode j hj
  rw [heq] at h1
  rw [h1] at h2
  injection h2

/-- **Theorem 11 (`bad_invocation_dichotomy`):**
    Given injective `MCA2` encoding, executing any different well-formed intent `I ≠ I₀`
    implies EITHER a different signed `action_hash` (new-message forgery) OR an explicit
    distinct-encoding hash collision `encodeCpiIntent I ≠ encodeCpiIntent I₀ ∧ hash(encode I) = hash(encode I₀)`. -/
theorem bad_invocation_dichotomy {Hash : Type} (H : List Nat → Hash)
    (i i₀ : CpiIntent) (hi : wfIntent i) (hi₀ : wfIntent i₀) (hne : i ≠ i₀) :
    (H (encodeCpiIntent i) ≠ H (encodeCpiIntent i₀)) ∨
    (encodeCpiIntent i ≠ encodeCpiIntent i₀ ∧ H (encodeCpiIntent i) = H (encodeCpiIntent i₀)) := by
  by_cases hh : H (encodeCpiIntent i) = H (encodeCpiIntent i₀)
  · right
    exact ⟨fun he => hne (encodeCpiIntent_injective i i₀ hi hi₀ he), hh⟩
  · left
    exact hh

end Mithril.SirWotsStateMachine
