import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Real.Basic
import Mathlib.Logic.Equiv.Defs

/-!
# Product-skeleton proposition: the product skeleton of order-independent decoders

## What is proved

Take a decoder that samples a DAG as `G = B ⊙ (Q M Qᵀ)`: a matrix `B` of independent
Bernoulli entries with symmetric success probabilities `p i j = p j i` is masked by the
orientation pattern of a random order `Q`.  Writing `r` for the (injective) rank of each
node in the order, the mask keeps `B i j` exactly when `r i < r j`.  For every order and
every target skeleton `t`, the probability that the skeleton of `G` equals `t` is
`∏_{i<j} Bern(p i j)(t i j)`.  The right side does not depend on the order, so the
undirected skeleton is a product of independent Bernoulli pair indicators and is
independent of the order.

## Relation to the method

This is the sampling scheme of BCNP's released decoder, the amortized baseline of the
paper.  The result states a limit of that scheme: whatever the data, it cannot express
dependence between the presence of different edges, nor between the skeleton and the order.
OMEN's decoder draws the parents of each node given the nodes already placed, so it is not
subject to this limit.

## Main results

* `OmenProofs.skeleton_law`: conditional form; for a fixed order the law of the skeleton is
  the product of pair Bernoullis.
* `OmenProofs.skeleton_indep_order`: joint form; when the order is drawn independently of
  `B`, `P(order = σ, skeleton = t) = μ σ * pairMass p t`.

## Implementation notes

Matrices are functions `Fin d → Fin d → Bool`, and probabilities are finite sums of the
product-Bernoulli mass `matMass` over all Boolean matrices.  The proof writes the skeleton
event as a product of per-coordinate factors (`cons`), exchanges the sum over matrices with
the product over coordinates, and pairs the coordinates `(a, b)` and `(b, a)`.
-/

namespace OmenProofs

open Finset

variable {d : ℕ}

/-- Bernoulli mass of the value `b` with success probability `p`. -/
def bern (p : ℝ) (b : Bool) : ℝ := if b then p else 1 - p

/-- Product-Bernoulli mass of a Boolean matrix `B` with entry probabilities `p`. -/
def matMass (p : Fin d → Fin d → ℝ) (B : Fin d → Fin d → Bool) : ℝ :=
  ∏ a, ∏ b, bern (p a b) (B a b)

/-- The decoder sample: entry `B a b` survives when `a` precedes `b` in the order. -/
def sample (r : Fin d → ℕ) (B : Fin d → Fin d → Bool) (a b : Fin d) : Bool :=
  B a b && decide (r a < r b)

/-- Skeleton indicator of the unordered pair `{a, b}`. -/
def skeleton (G : Fin d → Fin d → Bool) (a b : Fin d) : Bool := G a b || G b a

/-- Target mass: product of Bernoulli pair masses over `a < b`. -/
def pairMass (p : Fin d → Fin d → ℝ) (t : Fin d → Fin d → Bool) : ℝ :=
  ∏ a, ∏ b, if a < b then bern (p a b) (t a b) else 1

lemma sum_bern (p : ℝ) : ∑ b : Bool, bern p b = 1 := by
  rw [Fintype.sum_bool]
  simp [bern]

/-- With an injective rank, the skeleton of a decoder sample reads the single surviving entry. -/
lemma skeleton_sample (r : Fin d → ℕ) (hr : Function.Injective r) (B : Fin d → Fin d → Bool)
    {a b : Fin d} (hab : a ≠ b) :
    skeleton (sample r B) a b = if r a < r b then B a b else B b a := by
  have hne : r a ≠ r b := fun h => hab (hr h)
  unfold skeleton sample
  by_cases h : r a < r b
  · have h' : ¬ r b < r a := by omega
    rw [if_pos h]
    simp [h, h']
  · have h' : r b < r a := by omega
    rw [if_neg h]
    simp [h, h']

/-- Per-coordinate constraint factor: coordinate `(a, b)` carries the constraint of the pair
`{a, b}` exactly when `r a < r b`. -/
def cons (r : Fin d → ℕ) (t : Fin d → Fin d → Bool) (a b : Fin d) (β : Bool) : ℝ :=
  if r a < r b ∧ a < b then (if β = t a b then 1 else 0)
  else if r a < r b ∧ b < a then (if β = t b a then 1 else 0) else 1

lemma cons_mem (r : Fin d → ℕ) (t : Fin d → Fin d → Bool) (a b : Fin d) (β : Bool) :
    cons r t a b β = 0 ∨ cons r t a b β = 1 := by
  unfold cons
  split_ifs <;> simp

/-- The skeleton event holds iff every per-coordinate constraint factor equals one. -/
lemma event_iff (r : Fin d → ℕ) (hr : Function.Injective r) (t : Fin d → Fin d → Bool)
    (B : Fin d → Fin d → Bool) :
    (∀ a b, a < b → skeleton (sample r B) a b = t a b) ↔ ∀ a b, cons r t a b (B a b) = 1 := by
  constructor
  · intro h a b
    unfold cons
    by_cases h1 : r a < r b ∧ a < b
    · rw [if_pos h1]
      have e := h a b h1.2
      rw [skeleton_sample r hr B (ne_of_lt h1.2), if_pos h1.1] at e
      rw [if_pos e]
    · rw [if_neg h1]
      by_cases h2 : r a < r b ∧ b < a
      · rw [if_pos h2]
        have e := h b a h2.2
        rw [skeleton_sample r hr B (ne_of_lt h2.2)] at e
        have hn : ¬ r b < r a := by omega
        rw [if_neg hn] at e
        rw [if_pos e]
      · rw [if_neg h2]
  · intro h a b hlt
    rw [skeleton_sample r hr B (ne_of_lt hlt)]
    by_cases hrab : r a < r b
    · rw [if_pos hrab]
      have e := h a b
      unfold cons at e
      rw [if_pos ⟨hrab, hlt⟩] at e
      by_contra hne
      rw [if_neg hne] at e
      exact zero_ne_one e
    · have hne : r a ≠ r b := fun e => (ne_of_lt hlt) (hr e)
      have hba : r b < r a := by omega
      rw [if_neg hrab]
      have e := h b a
      unfold cons at e
      rw [if_neg (fun h' => absurd h'.2 (lt_asymm hlt)), if_pos ⟨hba, hlt⟩] at e
      by_contra hne'
      rw [if_neg hne'] at e
      exact zero_ne_one e

/-- The skeleton event is the product of the per-coordinate constraint factors. -/
lemma indicator_eq_prod (r : Fin d → ℕ) (hr : Function.Injective r)
    (t : Fin d → Fin d → Bool) (B : Fin d → Fin d → Bool) :
    (if (∀ a b, a < b → skeleton (sample r B) a b = t a b) then (1 : ℝ) else 0) =
      ∏ a, ∏ b, cons r t a b (B a b) := by
  by_cases hc : ∀ a b, a < b → skeleton (sample r B) a b = t a b
  · rw [if_pos hc]
    have h1 := (event_iff r hr t B).mp hc
    symm
    exact Finset.prod_eq_one fun a _ => Finset.prod_eq_one fun b _ => h1 a b
  · rw [if_neg hc]
    have hex : ∃ a b, cons r t a b (B a b) ≠ 1 := by
      by_contra hno
      push_neg at hno
      exact hc ((event_iff r hr t B).mpr hno)
    obtain ⟨a, b, hab⟩ := hex
    have h0 : cons r t a b (B a b) = 0 := (cons_mem r t a b (B a b)).resolve_right hab
    symm
    exact Finset.prod_eq_zero (Finset.mem_univ a) (Finset.prod_eq_zero (Finset.mem_univ b) h0)

/-- Summing a coordinate out of its factor. -/
lemma sum_cons_bern (r : Fin d → ℕ) (t : Fin d → Fin d → Bool) (p : Fin d → Fin d → ℝ)
    (a b : Fin d) :
    ∑ β : Bool, cons r t a b β * bern (p a b) β =
      (if r a < r b ∧ a < b then bern (p a b) (t a b) else 1) *
      (if r a < r b ∧ b < a then bern (p a b) (t b a) else 1) := by
  rw [Fintype.sum_bool]
  unfold cons
  by_cases h1 : r a < r b ∧ a < b
  · have h2 : ¬ (r a < r b ∧ b < a) := fun h => absurd h.2 (lt_asymm h1.2)
    rw [if_pos h1, if_pos h1, if_pos h1, if_neg h2]
    cases t a b <;> simp [bern]
  · by_cases h2 : r a < r b ∧ b < a
    · rw [if_neg h1, if_neg h1, if_neg h1, if_pos h2, if_pos h2, if_pos h2]
      cases t b a <;> simp [bern]
    · rw [if_neg h1, if_neg h1, if_neg h1, if_neg h2, if_neg h2, if_neg h2]
      simp [bern]

/-- Pair up the coordinates `(a, b)` and `(b, a)` of a double product. -/
lemma pair_prod (X Y : Fin d → Fin d → ℝ) :
    ∏ a, ∏ b, (X a b * Y a b) = ∏ a, ∏ b, (X a b * Y b a) := by
  calc ∏ a, ∏ b, (X a b * Y a b) = (∏ a, ∏ b, X a b) * ∏ a, ∏ b, Y a b := by
        simp only [Finset.prod_mul_distrib]
    _ = (∏ a, ∏ b, X a b) * ∏ a, ∏ b, Y b a := by rw [Finset.prod_comm (f := Y)]
    _ = ∏ a, ∏ b, (X a b * Y b a) := by simp only [Finset.prod_mul_distrib]

/-- Product-skeleton proposition, conditional form:
for every order, the skeleton law is the product of
pair Bernoullis. -/
theorem skeleton_law (p : Fin d → Fin d → ℝ) (hp : ∀ a b, p a b = p b a)
    (r : Fin d → ℕ) (hr : Function.Injective r) (t : Fin d → Fin d → Bool) :
    ∑ B : Fin d → Fin d → Bool,
        (if (∀ a b, a < b → skeleton (sample r B) a b = t a b) then matMass p B else 0) =
      pairMass p t := by
  -- Step 1: write the summand as a product of per-coordinate factors.
  have h1 : ∀ B : Fin d → Fin d → Bool,
      (if (∀ a b, a < b → skeleton (sample r B) a b = t a b) then matMass p B else 0) =
        ∏ a, ∏ b, (cons r t a b (B a b) * bern (p a b) (B a b)) := by
    intro B
    have hsplit : (if (∀ a b, a < b → skeleton (sample r B) a b = t a b) then matMass p B else 0) =
        (if (∀ a b, a < b → skeleton (sample r B) a b = t a b) then (1 : ℝ) else 0) * matMass p B := by
      split_ifs <;> simp
    rw [hsplit, indicator_eq_prod r hr t B, matMass]
    simp only [← Finset.prod_mul_distrib]
  rw [Finset.sum_congr rfl (fun B _ => h1 B)]
  -- Step 2: exchange sum and product (the coordinates of `B` are independent).
  have h2 : ∏ a, ∏ b, ∑ β : Bool, cons r t a b β * bern (p a b) β =
      ∑ B : Fin d → Fin d → Bool, ∏ a, ∏ b, (cons r t a b (B a b) * bern (p a b) (B a b)) := by
    simp_rw [Fintype.prod_sum]
  rw [← h2]
  simp_rw [sum_cons_bern r t p]
  -- Step 3: pair up the coordinates (a, b) and (b, a).
  refine Eq.trans (pair_prod _ _) ?_
  unfold pairMass
  refine Finset.prod_congr rfl (fun a _ => Finset.prod_congr rfl (fun b _ => ?_))
  try dsimp only
  by_cases hlt : a < b
  · rw [if_pos hlt]
    have hne : r a ≠ r b := fun e => (ne_of_lt hlt) (hr e)
    by_cases hrab : r a < r b
    · have hn : ¬ (r b < r a ∧ a < b) := fun h => absurd h.1 (by omega)
      rw [if_pos ⟨hrab, hlt⟩, if_neg hn, mul_one]
    · have hba : r b < r a := by omega
      have hn : ¬ (r a < r b ∧ a < b) := fun h => hrab h.1
      rw [if_neg hn, if_pos ⟨hba, hlt⟩, hp b a, one_mul]
  · have hn1 : ¬ (r a < r b ∧ a < b) := fun h => hlt h.2
    have hn2 : ¬ (r b < r a ∧ a < b) := fun h => hlt h.2
    rw [if_neg hlt, if_neg hn1, if_neg hn2, mul_one]

/-- Product-skeleton proposition, joint form:
if the order `σ` is drawn with probability `μ σ` independently
of `B`, then `P(order = σ, skeleton = t) = μ σ * pairMass p t`: the skeleton is independent of
the order and has the product law. -/
theorem skeleton_indep_order (p : Fin d → Fin d → ℝ) (hp : ∀ a b, p a b = p b a)
    (rank : Equiv.Perm (Fin d) → Fin d → ℕ) (hrank : ∀ σ, Function.Injective (rank σ))
    (μ : Equiv.Perm (Fin d) → ℝ) (σ : Equiv.Perm (Fin d)) (t : Fin d → Fin d → Bool) :
    μ σ * ∑ B : Fin d → Fin d → Bool,
        (if (∀ a b, a < b → skeleton (sample (rank σ) B) a b = t a b) then matMass p B else 0) =
      μ σ * pairMass p t := by
  rw [skeleton_law p hp (rank σ) (hrank σ) t]

end OmenProofs
