import OmenProofs.Acyclic
import OmenProofs.ProductSkeleton
import OmenProofs.Objective

/-!
# Machine-checked statements of the OMEN paper

* `OmenProofs.Acyclic`: every graph sampled by OMEN's decoder is acyclic (the acyclicity
  proposition).
* `OmenProofs.ProductSkeleton`: a decoder that masks independent Bernoulli edges by a random
  order has a product-form skeleton, independent of the order (the product-skeleton proposition).
* `OmenProofs.Objective`: the meta-training objective bounds the error of the graph
  marginal, and its minimizer recovers the true graph posterior (the joint-training proposition).
-/
