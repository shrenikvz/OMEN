import Mathlib.Logic.Relation
import Mathlib.Logic.Equiv.Defs
import Mathlib.Order.Basic
import Mathlib.Order.Fin.Basic

/-!
# Acyclicity proposition: every OMEN sample is acyclic

## What is proved

A directed graph whose edges all point forward in some ranking of its nodes has no directed
cycle, and the ranking is a topological order of the graph.

## Relation to the method

OMEN's decoder places nodes one at a time and draws the parents of each node only among the
nodes already placed.  Hence every sampled edge `i → j` satisfies `rank i < rank j`, where
`rank` is the position of a node in the sampled order.  This is the only property of the
decoder the proof uses, so every graph OMEN samples is a DAG by construction: no acyclicity
penalty and no rejection step is needed.

## Main results

* `OmenProofs.transGen_rank_lt`: along any directed path the rank strictly increases.
* `OmenProofs.acyclic_of_forward`: a graph whose edges go forward in a ranking has an
  irreflexive transitive closure, i.e. no directed cycle.
* `OmenProofs.omen_sample_acyclic`: the acyclicity proposition for a graph on `Fin d` and a sampled
  order `π`; the graph is acyclic and `π` is a topological order of it.

## Implementation notes

A graph is a relation `G : α → α → Prop`; a directed path of length at least one is
`Relation.TransGen G`.  The order is an equivalence `π : Fin d ≃ Fin d` from positions to
nodes, so `π.symm i` is the position at which node `i` was placed.
-/

namespace OmenProofs

/-- Along any directed path of a forward graph the rank strictly increases. -/
theorem transGen_rank_lt {α β : Type*} [Preorder β] (G : α → α → Prop) (r : α → β)
    (hG : ∀ i j, G i j → r i < r j) {a b : α} (h : Relation.TransGen G a b) : r a < r b := by
  induction h with
  | single hab => exact hG _ _ hab
  | tail _ hbc ih => exact lt_trans ih (hG _ _ hbc)

/-- A graph whose edges all go forward in a ranking has no directed cycle. -/
theorem acyclic_of_forward {α β : Type*} [Preorder β] (G : α → α → Prop) (r : α → β)
    (hG : ∀ i j, G i j → r i < r j) (a : α) : ¬ Relation.TransGen G a a :=
  fun h => lt_irrefl _ (transGen_rank_lt G r hG h)

/-- Acyclicity proposition.
Let `π : Fin d ≃ Fin d` send a position to the node placed there and let
`G` be any graph sampled by the node-placement decoder, i.e. every edge `i → j` has `i`
placed before `j`.  Then `G` has no directed cycle, and `π` lists the nodes in a
topological order of `G` (every path goes from an earlier to a later position). -/
theorem omen_sample_acyclic {d : ℕ} (π : Fin d ≃ Fin d) (G : Fin d → Fin d → Prop)
    (hG : ∀ i j, G i j → π.symm i < π.symm j) :
    (∀ a, ¬ Relation.TransGen G a a) ∧
      (∀ a b, Relation.TransGen G a b → π.symm a < π.symm b) :=
  ⟨fun a => acyclic_of_forward G π.symm hG a, fun _ _ h => transGen_rank_lt G π.symm hG h⟩

end OmenProofs
