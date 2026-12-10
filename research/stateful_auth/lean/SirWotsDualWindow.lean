/-
  SirWotsDualWindow.lean — Machine-Checked Lean 4.19 Safety Proof for Dual-Window W-SIR-WOTS (DW2)
  ================================================================================================
  Models payment-slot consumption and rotation in the following implementations.
  The separate spent-leaf guard is checked by implementation tests and is outside this model.
    - Rust: `research/sirwots_solana_wallet_dw2/src/windowed.rs`
    - Go:   `research/sirwots_go/windowed.go`

  Key design (per Codex review):
    - The modeled bitmap tracks `payment_slot ∈ [0..30]` (intent ID), NOT `leaf_idx` (one-time key)!
    - Replacements & cancellations use a FRESH `leaf_idx` with the SAME `payment_slot` -> at most
      one version of each intent can ever execute, while unrelated payments execute independently!
    - Leaf `31` is reserved for a rotation-only escape hatch (`rotationOnly`) that moves no funds
      and advances `window_id -> window_id + 1` if all 31 ordinary leaves were signed away.

  Proves (with 0 `sorry` and 0 custom axioms):
    1. `dual_window_intent_at_most_once`: No `(window_id, payment_slot)` can ever execute twice
       (even across replacements, out-of-order arrivals, and concurrent idempotent rollovers).
    2. `dual_window_stale_retired`: Rolling `w -> w + 1` (via payment rollover or rotation-only
       leaf 31) permanently retires all unspent payment slots of window `w`.
    3. `dual_window_unrelated_intents_independent`: Distinct payment slots `s₁ ≠ s₂` commute.
    4. `dual_window_eth_rbf_exclusive`: In Ethereum mode, every `execNonce` executes at most once.
-/

namespace SirWotsDualWindow

/-- Abstract Dual-Window state with ghost history of executed `(windowId, paymentSlot)` intents. -/
structure DWState (Root : Type) where
  windowId       : Nat
  curRoot        : Root
  nextRoot       : Root
  /-- On-chain intent bitmap: `spentSlot slot = true` iff `payment_slot` executed in `windowId`. -/
  spentSlot      : Nat → Bool
  execNonce      : Nat
  /-- Ghost history of all executed `(windowId, paymentSlot)` pairs. -/
  executedIntents : List (Nat × Nat)
  /-- Ghost history of all executed `execNonce` values (Ethereum mode). -/
  usedNonces     : List Nat

def DWState.init {Root : Type} (r0 r1 : Root) : DWState Root :=
  { windowId        := 0
    curRoot         := r0
    nextRoot        := r1
    spentSlot       := fun _ => false
    execNonce       := 0
    executedIntents := []
    usedNonces      := [] }

def markSlot (spent : Nat → Bool) (slot : Nat) : Nat → Bool :=
  fun x => if x = slot then true else spent x

def singletonSlot (slot : Nat) : Nat → Bool :=
  fun x => x == slot

/-- Dual-Window v2 transitions projected onto payment slots, windows and nonces. -/
inductive DWStep {Root : Type} [DecidableEq Root] :
    DWState Root → DWState Root → Prop where
  /-- In-window payment or replacement (uses any fresh `leaf < 31` binding `slot < 31`). -/
  | execIntent (s : DWState Root) (slot leaf : Nat) (isEth : Bool)
      (hslot : slot < 31)
      (hleaf : leaf < 31)
      (hunspent : s.spentSlot slot = false) :
      DWStep s
        { s with
          spentSlot       := markSlot s.spentSlot slot
          execNonce       := if isEth then s.execNonce + 1 else s.execNonce
          executedIntents := (s.windowId, slot) :: s.executedIntents
          usedNonces      := if isEth then s.execNonce :: s.usedNonces else s.usedNonces }
  /-- O(1) Rollover payment targeting `s.windowId + 1` (installs `futureRoot` for `w + 2`). -/
  | rolloverIntent (s : DWState Root) (slot leaf : Nat) (futureRoot : Root) (isEth : Bool)
      (hslot : slot < 31)
      (hleaf : leaf < 31) :
      DWStep s
        { windowId        := s.windowId + 1
          curRoot         := s.nextRoot
          nextRoot        := futureRoot
          spentSlot       := singletonSlot slot
          execNonce       := if isEth then s.execNonce + 1 else s.execNonce
          executedIntents := (s.windowId + 1, slot) :: s.executedIntents
          usedNonces      := if isEth then s.execNonce :: s.usedNonces else s.usedNonces }
  /-- Reserved leaf 31 rotation-only escape hatch: moves NO funds, advances `w -> w + 1`,
      installs `futureRoot`, and retires all unspent slots of window `w`! -/
  | rotationOnly (s : DWState Root) (futureRoot : Root) :
      DWStep s
        { windowId        := s.windowId + 1
          curRoot         := s.nextRoot
          nextRoot        := futureRoot
          spentSlot       := fun _ => false
          execNonce       := s.execNonce
          executedIntents := s.executedIntents
          usedNonces      := s.usedNonces }

inductive DWReachable {Root : Type} [DecidableEq Root] (r0 r1 : Root) :
    DWState Root → Prop where
  | init : DWReachable r0 r1 (DWState.init r0 r1)
  | step {s s' : DWState Root} : DWReachable r0 r1 s → DWStep s s' → DWReachable r0 r1 s'

structure DWInv {Root : Type} (s : DWState Root) : Prop where
  win_bound      : ∀ w slot, (w, slot) ∈ s.executedIntents → w ≤ s.windowId
  active_spent   : ∀ slot, (s.windowId, slot) ∈ s.executedIntents → s.spentSlot slot = true
  intents_nodup  : s.executedIntents.Nodup
  nonce_bound    : ∀ n, n ∈ s.usedNonces → n < s.execNonce
  nonces_nodup   : s.usedNonces.Nodup

theorem dwInv_init {Root : Type} (r0 r1 : Root) : DWInv (DWState.init r0 r1) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro w slot h; cases h
  · intro slot h; cases h
  · exact List.nodup_nil
  · intro n h; cases h
  · exact List.nodup_nil

theorem dwInv_step {Root : Type} [DecidableEq Root] {s s' : DWState Root}
    (hi : DWInv s) (hst : DWStep s s') : DWInv s' := by
  cases hst with
  | execIntent slot leaf isEth _ _ hunspent =>
    have hnotmem : (s.windowId, slot) ∉ s.executedIntents := by
      intro hmem
      have hsp := hi.active_spent slot hmem
      rw [hunspent] at hsp
      cases hsp
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro w sl hmem
      simp only [List.mem_cons] at hmem
      dsimp only
      rcases hmem with h | h
      · injection h with hw _; omega
      · exact hi.win_bound w sl h
    · intro sl hmem
      simp only [List.mem_cons] at hmem
      rcases hmem with h | h
      · injection h with _ hsl; subst hsl; simp [markSlot]
      · simp only [markSlot]; split
        · rfl
        · exact hi.active_spent sl h
    · exact List.nodup_cons.mpr ⟨hnotmem, hi.intents_nodup⟩
    · intro n hmem
      cases isEth with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at hmem ⊢
        exact hi.nonce_bound n hmem
      | true =>
        simp only [↓reduceIte, List.mem_cons] at hmem ⊢
        rcases hmem with rfl | h
        · omega
        · have := hi.nonce_bound n h; omega
    · cases isEth with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact hi.nonces_nodup
      | true =>
        simp only [↓reduceIte]
        have hnotn : s.execNonce ∉ s.usedNonces := by
          intro h; have := hi.nonce_bound s.execNonce h; omega
        exact List.nodup_cons.mpr ⟨hnotn, hi.nonces_nodup⟩
  | rolloverIntent slot leaf futureRoot isEth _ _ =>
    have hnotmem : (s.windowId + 1, slot) ∉ s.executedIntents := by
      intro hmem
      have hb := hi.win_bound (s.windowId + 1) slot hmem
      omega
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro w sl hmem
      simp only [List.mem_cons] at hmem
      dsimp only
      rcases hmem with h | h
      · injection h with hw _; omega
      · have := hi.win_bound w sl h; omega
    · intro sl hmem
      simp only [List.mem_cons] at hmem
      rcases hmem with h | h
      · injection h with _ hsl; subst hsl; simp [singletonSlot]
      · have := hi.win_bound (s.windowId + 1) sl h; omega
    · exact List.nodup_cons.mpr ⟨hnotmem, hi.intents_nodup⟩
    · intro n hmem
      cases isEth with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at hmem ⊢
        exact hi.nonce_bound n hmem
      | true =>
        simp only [↓reduceIte, List.mem_cons] at hmem ⊢
        rcases hmem with rfl | h
        · omega
        · have := hi.nonce_bound n h; omega
    · cases isEth with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact hi.nonces_nodup
      | true =>
        simp only [↓reduceIte]
        have hnotn : s.execNonce ∉ s.usedNonces := by
          intro h; have := hi.nonce_bound s.execNonce h; omega
        exact List.nodup_cons.mpr ⟨hnotn, hi.nonces_nodup⟩
  | rotationOnly futureRoot =>
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro w sl hmem
      dsimp only
      have := hi.win_bound w sl hmem; omega
    · intro sl hmem
      have := hi.win_bound (s.windowId + 1) sl hmem; omega
    · exact hi.intents_nodup
    · exact hi.nonce_bound
    · exact hi.nonces_nodup

/-- **Theorem 1 (`dual_window_intent_at_most_once`):**
    No `(window_id, payment_slot)` intent can ever execute twice — even when replaced or cancelled
    using fresh one-time leaves! -/
theorem dual_window_intent_at_most_once {Root : Type} [DecidableEq Root] {r0 r1 : Root}
    {s : DWState Root} (hr : DWReachable r0 r1 s) : s.executedIntents.Nodup := by
  have hinv : DWInv s := by
    induction hr with
    | init => exact dwInv_init r0 r1
    | step _ hst ih => exact dwInv_step ih hst
  exact hinv.intents_nodup

/-- **Theorem 2 (`dual_window_stale_retired`):**
    Rolling `w -> w + 1` (via payment rollover or reserved leaf 31 rotation-only escape) permanently
    retires all unspent payment slots of any retired window `w < s.windowId`. -/
theorem dual_window_stale_retired {Root : Type} [DecidableEq Root] {s s' : DWState Root}
    (hst : DWStep s s') (w slot : Nat) (hw : w < s.windowId)
    (hnew : (w, slot) ∈ s'.executedIntents) : (w, slot) ∈ s.executedIntents := by
  cases hst with
  | execIntent sl _ _ _ _ _ =>
    simp only [List.mem_cons] at hnew
    rcases hnew with h | h
    · injection h with heq _; omega
    · exact h
  | rolloverIntent sl _ _ _ _ _ =>
    simp only [List.mem_cons] at hnew
    rcases hnew with h | h
    · injection h with heq _; omega
    · exact h
  | rotationOnly _ =>
    exact hnew

/-- **Theorem 3 (`dual_window_unrelated_intents_independent`):**
    Marking distinct payment slots `s₁ ≠ s₂` commutes: Bob's payment on `s₂` succeeds identically
    before or after Alice's original or replacement payment on `s₁`. -/
theorem dual_window_unrelated_intents_independent
    (spent : Nat → Bool) (s₁ s₂ : Nat) (hne : s₁ ≠ s₂) :
    markSlot (markSlot spent s₁) s₂ = markSlot (markSlot spent s₂) s₁ := by
  funext x
  simp only [markSlot]
  by_cases h1 : x = s₁ <;> by_cases h2 : x = s₂
  · subst h1; exact absurd h2 hne
  · simp [h1, h2]
  · simp [h1, h2]
  · simp [h1, h2]

/-- **Theorem 4 (`dual_window_eth_rbf_exclusive`):**
    In Ethereum mode, every `execNonce` executes at most ONCE. -/
theorem dual_window_eth_rbf_exclusive {Root : Type} [DecidableEq Root] {r0 r1 : Root}
    {s : DWState Root} (hr : DWReachable r0 r1 s) : s.usedNonces.Nodup := by
  have hinv : DWInv s := by
    induction hr with
    | init => exact dwInv_init r0 r1
    | step _ hst ih => exact dwInv_step ih hst
  exact hinv.nonces_nodup

end SirWotsDualWindow
