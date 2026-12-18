import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Algebra.BigOperators.Field

/-!
# Joint-training proposition: the meta-training objective bounds the graph-marginal error

## What is proved

Datasets `x : X`, orders `o : P` and graphs `g : G` range over finite types.  The simulator
gives a data distribution `px` and, for each dataset, a joint posterior `S x o g` over
(order, graph); the model gives `Q x o g ≥ 0`.  The model may vanish but must be positive
wherever the simulator is (support domination `Q x o g = 0 → S x o g = 0`).  The exact
joint negative log-likelihood objective is

  `J Q = ∑ x, px x * ∑ o, ∑ g, S x o g * (-log (Q x o g))`.

The excess objective `J Q - J S` equals the expected KL divergence between the joint
posteriors, and it bounds from above the expected KL divergence between the graph
marginals.  Consequently a model that attains the simulator's objective value has the
simulator's graph marginal on every dataset of positive probability.

## Relation to the method

OMEN is trained on simulated (dataset, order, graph) triples by minimizing the negative
log-likelihood of the joint (order, graph) sample, while the quantity of interest at test
time is the posterior over graphs alone.  The bound shows that driving the joint objective
to its minimum also drives the graph marginal of the model to the true graph posterior.
Support domination is assumed, not full support, because OMEN gives mass zero to
order-graph pairs in which an edge points backward in the order.

## Main results

* `OmenProofs.log_sum_le'`: the log-sum inequality under support domination.
* `OmenProofs.kl_marginal_le_kl_joint`: KL between graph marginals ≤ KL between joints.
* `OmenProofs.objective_gap`: `J Q - J S = ∑ x, px x * KL(S x ‖ Q x)`.
* `OmenProofs.marginal_kl_le_objective_gap`: expected marginal KL ≤ `J Q - J S`.
* `OmenProofs.gibbs`, `OmenProofs.gibbs_eq_zero_iff`: KL ≥ 0, with equality iff the
  distributions agree.
* `OmenProofs.minimizer_recovers_marginal`: the joint-training proposition; `J Q ≤ J S` forces
  equal graph
  marginals on every dataset of positive probability.

## Implementation notes

Distributions are real-valued functions on finite types with explicit nonnegativity and
normalization hypotheses.  Conventions: `Real.log 0 = 0`, so `0 * log (0 / q) = 0`.
-/

namespace OmenProofs

open Finset

/-- Finite KL divergence `∑ i, p i * log (p i / q i)`. -/
noncomputable def kl {ι : Type*} [Fintype ι] (p q : ι → ℝ) : ℝ := ∑ i, p i * Real.log (p i / q i)

/-- Log-sum inequality for strictly positive denominators, from Jensen for `x ↦ x log x`. -/
theorem log_sum_le {ι : Type*} (s : Finset ι) (a b : ι → ℝ) (ha : ∀ i ∈ s, 0 ≤ a i)
    (hb : ∀ i ∈ s, 0 < b i) :
    (∑ i ∈ s, a i) * Real.log ((∑ i ∈ s, a i) / (∑ i ∈ s, b i)) ≤
      ∑ i ∈ s, a i * Real.log (a i / b i) := by
  rcases s.eq_empty_or_nonempty with rfl | hs
  · simp
  set A := ∑ i ∈ s, a i with hA
  set B := ∑ i ∈ s, b i with hB
  have hBpos : 0 < B := Finset.sum_pos hb hs
  have hw0 : ∀ i ∈ s, 0 ≤ b i / B := fun i hi => div_nonneg (le_of_lt (hb i hi)) hBpos.le
  have hw1 : ∑ i ∈ s, b i / B = 1 := by
    rw [← Finset.sum_div, div_self hBpos.ne']
  have hmem : ∀ i ∈ s, a i / b i ∈ Set.Ici (0 : ℝ) :=
    fun i hi => div_nonneg (ha i hi) (le_of_lt (hb i hi))
  have J := Real.convexOn_mul_log.map_sum_le hw0 hw1 hmem
  simp only [smul_eq_mul] at J
  have hsum : ∑ i ∈ s, b i / B * (a i / b i) = A / B := by
    rw [hA, Finset.sum_div]
    refine Finset.sum_congr rfl (fun i hi => ?_)
    have : b i ≠ 0 := (hb i hi).ne'
    field_simp
  have hrhs : ∑ i ∈ s, b i / B * (a i / b i * Real.log (a i / b i)) =
      (∑ i ∈ s, a i * Real.log (a i / b i)) / B := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun i hi => ?_)
    have : b i ≠ 0 := (hb i hi).ne'
    field_simp
  rw [hsum, hrhs] at J
  have h2 := mul_le_mul_of_nonneg_left J hBpos.le
  have e1 : B * (A / B * Real.log (A / B)) = A * Real.log (A / B) := by
    field_simp
  have e2 : B * ((∑ i ∈ s, a i * Real.log (a i / b i)) / B) =
      ∑ i ∈ s, a i * Real.log (a i / b i) := by
    field_simp
  rw [e1, e2] at h2
  exact h2

/-- Log-sum inequality under support domination: `b ≥ 0` and `b i = 0 → a i = 0`. -/
theorem log_sum_le' {ι : Type*} (s : Finset ι) (a b : ι → ℝ) (ha : ∀ i ∈ s, 0 ≤ a i)
    (hb : ∀ i ∈ s, 0 ≤ b i) (hab : ∀ i ∈ s, b i = 0 → a i = 0) :
    (∑ i ∈ s, a i) * Real.log ((∑ i ∈ s, a i) / (∑ i ∈ s, b i)) ≤
      ∑ i ∈ s, a i * Real.log (a i / b i) := by
  classical
  have hA : ∑ i ∈ s with 0 < b i, a i = ∑ i ∈ s, a i := by
    refine Finset.sum_filter_of_ne (fun i hi hne => ?_)
    rcases (hb i hi).lt_or_eq with h | h
    · exact h
    · exact absurd (hab i hi h.symm) hne
  have hB : ∑ i ∈ s with 0 < b i, b i = ∑ i ∈ s, b i := by
    refine Finset.sum_filter_of_ne (fun i hi hne => ?_)
    exact lt_of_le_of_ne (hb i hi) (Ne.symm hne)
  have hR : ∑ i ∈ s with 0 < b i, a i * Real.log (a i / b i) =
      ∑ i ∈ s, a i * Real.log (a i / b i) := by
    refine Finset.sum_filter_of_ne (fun i hi hne => ?_)
    rcases (hb i hi).lt_or_eq with h | h
    · exact h
    · exact absurd (by rw [hab i hi h.symm, zero_mul]) hne
  rw [← hA, ← hB, ← hR]
  exact log_sum_le _ a b (fun i hi => ha i (Finset.mem_filter.mp hi).1)
    (fun i hi => (Finset.mem_filter.mp hi).2)

/-- Marginalizing the order cannot increase KL: `KL(S_G ‖ Q_G) ≤ KL(S ‖ Q)`. -/
theorem kl_marginal_le_kl_joint {P G : Type*} [Fintype P] [Fintype G] (s q : P → G → ℝ)
    (hs : ∀ o g, 0 ≤ s o g) (hq : ∀ o g, 0 ≤ q o g) (hsq : ∀ o g, q o g = 0 → s o g = 0) :
    kl (fun g => ∑ o, s o g) (fun g => ∑ o, q o g) ≤
      ∑ o, ∑ g, s o g * Real.log (s o g / q o g) := by
  unfold kl
  rw [Finset.sum_comm]
  exact Finset.sum_le_sum fun g _ =>
    log_sum_le' Finset.univ (fun o => s o g) (fun o => q o g) (fun o _ => hs o g)
      (fun o _ => hq o g) (fun o _ => hsq o g)

/-- Gibbs' inequality for normalized distributions under support domination. -/
theorem gibbs {ι : Type*} [Fintype ι] (p q : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hpq : ∀ i, q i = 0 → p i = 0) (hp1 : ∑ i, p i = 1) (hq1 : ∑ i, q i = 1) : 0 ≤ kl p q := by
  have := log_sum_le' Finset.univ p q (fun i _ => hp i) (fun i _ => hq i) (fun i _ => hpq i)
  rw [hp1, hq1] at this
  simpa [kl] using this

/-- Equality in Gibbs' inequality: `KL(p ‖ q) = 0` iff `p = q`. -/
theorem gibbs_eq_zero_iff {ι : Type*} [Fintype ι] (p q : ι → ℝ) (hp : ∀ i, 0 ≤ p i)
    (hq : ∀ i, 0 ≤ q i) (hpq : ∀ i, q i = 0 → p i = 0) (hp1 : ∑ i, p i = 1)
    (hq1 : ∑ i, q i = 1) : kl p q = 0 ↔ p = q := by
  classical
  constructor
  · intro h0
    set t := (Finset.univ : Finset ι).filter (fun i => 0 < q i) with ht
    have hpos : ∀ i ∈ t, 0 < q i := fun i hi => (Finset.mem_filter.mp hi).2
    have hzero_off : ∀ i, i ∉ t → q i = 0 ∧ p i = 0 := by
      intro i hi
      have hqi : q i = 0 := by
        by_contra hne
        exact hi (Finset.mem_filter.mpr ⟨Finset.mem_univ i, lt_of_le_of_ne (hq i) (Ne.symm hne)⟩)
      exact ⟨hqi, hpq i hqi⟩
    have hq1' : ∑ i ∈ t, q i = 1 := by
      rw [ht, Finset.sum_filter_of_ne (fun i _ hne => lt_of_le_of_ne (hq i) (Ne.symm hne)), hq1]
    have hp1' : ∑ i ∈ t, p i = 1 := by
      rw [← hp1]
      refine Finset.sum_subset (Finset.subset_univ t) (fun i _ hi => (hzero_off i hi).2)
    have hmem : ∀ i ∈ t, p i / q i ∈ Set.Ici (0 : ℝ) :=
      fun i hi => div_nonneg (hp i) (le_of_lt (hpos i hi))
    have hsum : ∑ i ∈ t, q i • (p i / q i) = 1 := by
      rw [← hp1']
      exact Finset.sum_congr rfl (fun i hi => by rw [smul_eq_mul]; field_simp [(hpos i hi).ne'])
    have hrhs : ∑ i ∈ t, q i • (p i / q i * Real.log (p i / q i)) = kl p q := by
      unfold kl
      have e : ∑ i ∈ t, q i • (p i / q i * Real.log (p i / q i)) =
          ∑ i ∈ t, p i * Real.log (p i / q i) :=
        Finset.sum_congr rfl (fun i hi => by rw [smul_eq_mul]; field_simp [(hpos i hi).ne'])
      rw [e]
      refine Finset.sum_subset (Finset.subset_univ t) (fun i _ hi => ?_)
      rw [(hzero_off i hi).2, zero_mul]
    have heq : (∑ i ∈ t, q i • (p i / q i)) * Real.log (∑ i ∈ t, q i • (p i / q i)) =
        ∑ i ∈ t, q i • (p i / q i * Real.log (p i / q i)) := by
      rw [hsum, hrhs, h0, Real.log_one, mul_zero]
    have hall := (Real.strictConvexOn_mul_log.map_sum_eq_iff_of_pos (t := t) (w := q)
      (p := fun i => p i / q i) hpos hq1' hmem).mp heq
    funext i
    by_cases hi : i ∈ t
    · have hc : ∑ k ∈ t, q k • (p k / q k) = ∑ k ∈ t, q k • (p i / q i) :=
        Finset.sum_congr rfl (fun k hk => congrArg (fun z => q k • z) (hall hk hi))
      rw [hsum, ← Finset.sum_smul, hq1', one_smul] at hc
      exact (div_eq_one_iff_eq (hpos i hi).ne').mp hc.symm
    · obtain ⟨hqi, hpi⟩ := hzero_off i hi
      rw [hqi, hpi]
  · rintro rfl
    unfold kl
    refine Finset.sum_eq_zero (fun i _ => ?_)
    by_cases h : p i = 0
    · rw [h, zero_mul]
    · rw [div_self h, Real.log_one, mul_zero]

/-- Exact joint negative log-likelihood objective. -/
noncomputable def objective {X P G : Type*} [Fintype X] [Fintype P] [Fintype G]
    (px : X → ℝ) (S Q : X → P → G → ℝ) : ℝ :=
  ∑ x, px x * ∑ o, ∑ g, S x o g * (-Real.log (Q x o g))

/-- `J Q - J S` is the expected joint KL divergence. -/
theorem objective_gap {X P G : Type*} [Fintype X] [Fintype P] [Fintype G]
    (px : X → ℝ) (S Q : X → P → G → ℝ) (hSQ : ∀ x o g, Q x o g = 0 → S x o g = 0) :
    objective px S Q - objective px S S =
      ∑ x, px x * ∑ o, ∑ g, S x o g * Real.log (S x o g / Q x o g) := by
  unfold objective
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun x _ => ?_)
  rw [← mul_sub, ← Finset.sum_sub_distrib]
  congr 1
  refine Finset.sum_congr rfl (fun o _ => ?_)
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun g _ => ?_)
  by_cases h0 : S x o g = 0
  · simp [h0]
  · have hq : Q x o g ≠ 0 := fun h => h0 (hSQ x o g h)
    rw [Real.log_div h0 hq]
    ring

/-- Expected marginal KL is at most the objective gap. -/
theorem marginal_kl_le_objective_gap {X P G : Type*} [Fintype X] [Fintype P] [Fintype G]
    (px : X → ℝ) (hpx : ∀ x, 0 ≤ px x) (S Q : X → P → G → ℝ) (hS : ∀ x o g, 0 ≤ S x o g)
    (hQ : ∀ x o g, 0 ≤ Q x o g) (hSQ : ∀ x o g, Q x o g = 0 → S x o g = 0) :
    ∑ x, px x * kl (fun g => ∑ o, S x o g) (fun g => ∑ o, Q x o g) ≤
      objective px S Q - objective px S S := by
  rw [objective_gap px S Q hSQ]
  exact Finset.sum_le_sum fun x _ =>
    mul_le_mul_of_nonneg_left (kl_marginal_le_kl_joint (S x) (Q x) (hS x) (hQ x) (hSQ x)) (hpx x)

/-- Support domination passes to the graph marginals. -/
lemma marginal_support {P G : Type*} [Fintype P] (s q : P → G → ℝ)
    (hq : ∀ o g, 0 ≤ q o g) (hsq : ∀ o g, q o g = 0 → s o g = 0) (g : G) :
    ∑ o, q o g = 0 → ∑ o, s o g = 0 := by
  intro h
  have hall := (Finset.sum_eq_zero_iff_of_nonneg (fun o _ => hq o g)).mp h
  exact Finset.sum_eq_zero (fun o ho => hsq o g (hall o ho))

/-- Joint-training proposition:
a model whose objective is no larger than the simulator posterior's (for
example a minimizer over a family containing it) has the simulator's graph marginal on every
dataset of positive probability. -/
theorem minimizer_recovers_marginal {X P G : Type*} [Fintype X] [Fintype P] [Fintype G]
    (px : X → ℝ) (hpx : ∀ x, 0 ≤ px x) (S Q : X → P → G → ℝ) (hS : ∀ x o g, 0 ≤ S x o g)
    (hQ : ∀ x o g, 0 ≤ Q x o g) (hSQ : ∀ x o g, Q x o g = 0 → S x o g = 0)
    (hS1 : ∀ x, ∑ o, ∑ g, S x o g = 1) (hQ1 : ∀ x, ∑ o, ∑ g, Q x o g = 1)
    (hmin : objective px S Q ≤ objective px S S) :
    ∀ x, 0 < px x → (fun g => ∑ o, S x o g) = (fun g => ∑ o, Q x o g) := by
  intro x hx
  have hm1 : ∀ y, ∑ g, ∑ o, S y o g = 1 := fun y => by rw [Finset.sum_comm]; exact hS1 y
  have hq1 : ∀ y, ∑ g, ∑ o, Q y o g = 1 := fun y => by rw [Finset.sum_comm]; exact hQ1 y
  have hnn : ∀ y g, 0 ≤ ∑ o, S y o g := fun y g => Finset.sum_nonneg fun o _ => hS y o g
  have hqn : ∀ y g, 0 ≤ ∑ o, Q y o g := fun y g => Finset.sum_nonneg fun o _ => hQ y o g
  have hnonneg : ∀ y, 0 ≤ kl (fun g => ∑ o, S y o g) (fun g => ∑ o, Q y o g) := fun y =>
    gibbs _ _ (hnn y) (hqn y) (marginal_support (S y) (Q y) (hQ y) (hSQ y)) (hm1 y) (hq1 y)
  have hle := marginal_kl_le_objective_gap px hpx S Q hS hQ hSQ
  have htot : ∑ y, px y * kl (fun g => ∑ o, S y o g) (fun g => ∑ o, Q y o g) ≤ 0 := by linarith
  have hterms : ∀ y ∈ (Finset.univ : Finset X),
      0 ≤ px y * kl (fun g => ∑ o, S y o g) (fun g => ∑ o, Q y o g) :=
    fun y _ => mul_nonneg (hpx y) (hnonneg y)
  have hzero := (Finset.sum_eq_zero_iff_of_nonneg hterms).mp
    (le_antisymm htot (Finset.sum_nonneg hterms)) x (Finset.mem_univ x)
  have hkl : kl (fun g => ∑ o, S x o g) (fun g => ∑ o, Q x o g) = 0 := by
    rcases mul_eq_zero.mp hzero with h | h
    · exact absurd h hx.ne'
    · exact h
  exact (gibbs_eq_zero_iff _ _ (hnn x) (hqn x)
    (marginal_support (S x) (Q x) (hQ x) (hSQ x)) (hm1 x) (hq1 x)).mp hkl

end OmenProofs
