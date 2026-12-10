/-
Copyright (c) 2026. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Melissa Monfared
-/
import LeanMachineLearning.ReinforcementLearning.MDP.Discounted.RandomRuns

/-!
# Looking at past rewards gains nothing

The history on slide 58 of Chengchun Shi's Lecture 1 contains the past rewards, while the
policies of goal 0 look only at the past states and actions. This file proves L30, that the
difference does not matter. In our world the rewards are fixed by the states and the actions,
so the random runs of any LML algorithm, even one that reads the past rewards, are the random
runs of a policy of goal 0 built from it (D18). The proof uses LML's
`IsAlgEnvSeq.map_trajectory`, the uniqueness of the law of random runs. Theorems A and B then
hold for every LML algorithm.

Labels such as D18 refer to the goal 4 blueprint. The main statement of every piece has a
comment in three parts, in words, as a formula, and its source.
-/

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory
open scoped NNReal ENNReal

noncomputable section

namespace Learning

/-! ### Algorithms that also look at past rewards -/

section AnyAlgorithm

variable {S A : Type*} [Fintype S] [Fintype A]
  [MeasurableSpace S] [MeasurableSingletonClass S] [MeasurableSpace A] [MeasurableSingletonClass A]

namespace TimeVaryingMDP

variable (M : TimeVaryingMDP S A)

/-- The history of LML rounds made of the given states and actions, with the rewards that the
world pays for them. -/
def fillRewards {n : ℕ} (past : Fin n → S × A) : Hist S A ℝ n :=
  fun i => ((past i).1, (past i).2, M.r i (past i).1 (past i).2)

/-- **D18. The policy of goal 0 built from an LML algorithm.**

In words. The policy plays each action with the probability that the algorithm gives it after
the same states and actions, together with the rewards that the world pays for them.

Formula. `π_n(a | past, s) = alg_n(a | past with its rewards, s)`.

Source. Slide 58 of Lecture 1, where the observed history also contains the past rewards. -/
def policyOf (alg : Algorithm S A ℝ) : HistoryPolicy S A where
  prob t past s a := (alg.policy t (M.fillRewards past, s) {a}).toReal
  nonneg _ _ _ _ := ENNReal.toReal_nonneg
  sum_eq_one t past s := by
    show ∑ a, (alg.policy t (M.fillRewards past, s) {a}).toReal = 1
    rw [← ENNReal.toReal_sum (f := fun a => alg.policy t (M.fillRewards past, s) {a})
        fun a _ => measure_ne_top _ _,
      sum_measure_singleton, Finset.coe_univ, measure_univ, ENNReal.toReal_one]

theorem policyOf_prob (alg : Algorithm S A ℝ) (t : ℕ) (past : Fin t → S × A) (s : S) (a : A) :
    (M.policyOf alg).prob t past s a = (alg.policy t (M.fillRewards past, s) {a}).toReal :=
  rfl

/-- **L26** for any LML algorithm. Along almost every random run, the reward of each round is
the reward of its state and its action. -/
theorem feedback_ae_eq_of_alg (alg : Algorithm S A ℝ) (s₀ : S) (t : ℕ) :
    ∀ᵐ ω ∂(trajMeasure alg (M.toEnvironment s₀)),
      IT.feedback t ω = M.r t (IT.obs t ω) (IT.action t ω) := by
  filter_upwards [IsDeterministicEnv.feedback_ae_eq
    (IT.isAlgEnvSeq_trajMeasure alg (M.toEnvironment s₀)) t] with ω hω
  exact hω.trans (congrFun (M.feedbackFun_toEnvironment s₀ t) _)

/-- On a history whose rewards are the ones the world pays, an LML algorithm and the policy built
from it choose each action with the same probability. -/
theorem policy_eq_policyOf (alg : Algorithm S A ℝ) (n : ℕ) (h : Hist S A ℝ n) (s : S)
    (hh : ∀ i : Fin n, (h i).feedback = M.r i (h i).obs (h i).action) :
    alg.policy n (h, s) = (M.policyOf alg).toAlgorithm.policy n (h, s) := by
  have hfill : M.fillRewards (histPairs h) = h :=
    funext fun i => Prod.ext rfl (Prod.ext rfl (hh i).symm)
  refine Measure.ext_of_singleton fun a => ?_
  rw [HistoryPolicy.toAlgorithm_policy_apply, HistoryPolicy.actionKernel_apply_singleton,
    policyOf_prob, hfill, ENNReal.ofReal_toReal (measure_ne_top (alg.policy n (h, s)) {a})]

/-- The random runs of any LML algorithm in our world are random runs of the policy of goal 0
built from it. -/
theorem isAlgEnvSeq_policyOf (alg : Algorithm S A ℝ) (s₀ : S) :
    IsAlgEnvSeq IT.obs IT.action IT.feedback (M.policyOf alg).toAlgorithm (M.toEnvironment s₀)
      (trajMeasure alg (M.toEnvironment s₀)) where
  hasCondDistrib_obs n :=
    (IT.isAlgEnvSeq_trajMeasure alg (M.toEnvironment s₀)).hasCondDistrib_obs n
  hasCondDistrib_feedback n :=
    (IT.isAlgEnvSeq_trajMeasure alg (M.toEnvironment s₀)).hasCondDistrib_feedback n
  hasCondDistrib_action n := by
    have h := (IT.isAlgEnvSeq_trajMeasure alg (M.toEnvironment s₀)).hasCondDistrib_action n
    have hX : Measurable fun ω : ℕ → Round S A ℝ =>
        (history IT.obs IT.action IT.feedback n ω, IT.obs n ω) := by
      rw [IT.history_obs_action_feedback]
      exact (IT.measurable_hist n).prodMk (IT.measurable_obs n)
    have hG : MeasurableSet {x : Hist S A ℝ n × S |
        ∀ i : Fin n, (x.1 i).feedback = M.r i (x.1 i).obs (x.1 i).action} := by
      rw [Set.ofPred_forall]
      exact MeasurableSet.iInter fun i => measurableSet_eq_fun (by fun_prop)
        (Measurable.comp (g := fun sa : S × A => M.r i sa.1 sa.2)
          (f := fun x : Hist S A ℝ n × S => ((x.1 i).obs, (x.1 i).action))
          Measurable.of_discrete (by fun_prop))
    have hgood : ∀ᵐ x ∂((trajMeasure alg (M.toEnvironment s₀)).map
        fun ω => (history IT.obs IT.action IT.feedback n ω, IT.obs n ω)),
        ∀ i : Fin n, (x.1 i).feedback = M.r i (x.1 i).obs (x.1 i).action :=
      (ae_map_iff hX.aemeasurable hG).mpr (by
        filter_upwards [ae_all_iff.mpr fun i : Fin n => M.feedback_ae_eq_of_alg alg s₀ i]
          with ω hω
        exact hω)
    have hae : alg.policy n =ᵐ[(trajMeasure alg (M.toEnvironment s₀)).map
        fun ω => (history IT.obs IT.action IT.feedback n ω, IT.obs n ω)]
        (M.policyOf alg).toAlgorithm.policy n := by
      filter_upwards [hgood] with x hx
      exact M.policy_eq_policyOf alg n x.1 x.2 hx
    exact { aemeasurable := h.aemeasurable, map_eq := h.map_eq.trans (Measure.compProd_congr hae) }

/-- **L30. Looking at past rewards gains nothing.**

In words. In our world the rewards are fixed by the states and the actions, so an LML algorithm
that also reads the past rewards has exactly the same random runs as the policy of goal 0 built
from it.

Formula. `trajMeasure alg env = trajMeasure π_alg env`, where `π_alg` is D18.

Source. Slide 58, where the history `S̄_t` contains the past rewards. Our own proof, from
LML's `IsAlgEnvSeq.map_trajectory`, the uniqueness of the law of random runs. -/
theorem trajMeasure_eq_policyOf (alg : Algorithm S A ℝ) (s₀ : S) :
    trajMeasure alg (M.toEnvironment s₀) =
      trajMeasure (M.policyOf alg).toAlgorithm (M.toEnvironment s₀) := by
  have h := (M.isAlgEnvSeq_policyOf alg s₀).map_trajectory
  have htraj : (trajectory IT.obs IT.action IT.feedback :
      (ℕ → Round S A ℝ) → ℕ → Round S A ℝ) = id := by
    funext ω n
    rfl
  rwa [htraj, Measure.map_id] at h

/-- The value over random runs of any LML algorithm, the definition of slide 64. -/
def algValue (alg : Algorithm S A ℝ) (s₀ : S) : ℝ :=
  ∫ ω, ∑' t, (M.γ : ℝ) ^ t * IT.feedback t ω ∂(trajMeasure alg (M.toEnvironment s₀))

theorem algValue_eq_runValue (alg : Algorithm S A ℝ) (s₀ : S) :
    M.algValue alg s₀ = M.runValue (M.policyOf alg) s₀ := by
  rw [algValue, M.trajMeasure_eq_policyOf alg s₀]
  rfl

theorem algValue_eq_histValue [DecidableEq S] (alg : Algorithm S A ℝ) (s₀ : S) :
    M.algValue alg s₀ = M.histValue (M.policyOf alg) s₀ := by
  rw [M.algValue_eq_runValue, M.runValue_eq_histValue]

/-- **T11 for every LML algorithm, Theorem B.** In a world that changes over time, no LML
algorithm, not even one that reads the past rewards, beats `V*_0` over random runs. -/
theorem algValue_le_optValue [Nonempty A] (alg : Algorithm S A ℝ) (s₀ : S) :
    M.algValue alg s₀ ≤ M.optValue 0 s₀ := by
  rw [M.algValue_eq_runValue]
  exact M.runValue_le_optValue _ s₀

end TimeVaryingMDP

/-- **T11 for every LML algorithm, Theorem A.** In an MDP, no LML algorithm, not even one that
reads the past rewards, beats `V*` over random runs. -/
theorem FiniteMDP.algValue_le_optV [Nonempty A] (M : FiniteMDP S A) (alg : Algorithm S A ℝ)
    (s₀ : S) : M.toTimeVarying.algValue alg s₀ ≤ M.optV s₀ := by
  rw [M.toTimeVarying.algValue_eq_runValue]
  exact M.runValue_le_optV _ s₀

end AnyAlgorithm

end Learning
