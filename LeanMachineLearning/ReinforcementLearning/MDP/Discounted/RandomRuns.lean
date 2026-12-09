/-
Copyright (c) 2026. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Melissa Monfared
-/
import LeanMachineLearning.ReinforcementLearning.MDP.Discounted.OptimalPolicy
import LeanMachineLearning.SequentialLearning.IonescuTulceaSpace

/-!
# Values over random runs

Goal 4 of the RL plan. Slide 64 of Chengchun Shi's Lecture 1 defines the value of a policy as
an average over random runs. Goal 0 computes the same value step by step from probabilities
(D13 in `OptimalPolicy.lean`). This file proves that the two agree, with the random runs that
LML builds for its bandits, the trajectory measure `trajMeasure` of
`SequentialLearning/IonescuTulceaSpace.lean`.

Step 1 puts our worlds and policies inside LML. A world that changes over time becomes an LML
environment whose observations are states and whose feedbacks are rewards (D15), and a policy
that remembers the past becomes an LML algorithm (D16).

Labels such as D15 refer to the goal 4 blueprint. The main statement of every piece has a
comment in three parts, in words, as a formula, and its source.
-/

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory
open scoped NNReal ENNReal

noncomputable section

namespace Learning

/-! ### Probability vectors and histories -/

section Helpers

/-- A probability vector on a finite set, as a probability mass function. -/
def pmfOfVec {X : Type*} [Fintype X] (p : X → ℝ) (h0 : ∀ x, 0 ≤ p x) (h1 : ∑ x, p x = 1) :
    PMF X :=
  PMF.ofFintype (fun x => ENNReal.ofReal (p x)) (by
    rw [← ENNReal.ofReal_sum_of_nonneg (fun x _ => h0 x), h1, ENNReal.ofReal_one])

theorem pmfOfVec_apply {X : Type*} [Fintype X] (p : X → ℝ) (h0 : ∀ x, 0 ≤ p x)
    (h1 : ∑ x, p x = 1) (x : X) : pmfOfVec p h0 h1 x = ENNReal.ofReal (p x) := rfl

/-- The states and actions of a history of LML rounds, without the rewards. -/
def histPairs {S A : Type*} {n : ℕ} (h : Hist S A ℝ n) : Fin n → S × A :=
  fun i => ((h i).obs, (h i).action)

end Helpers

/-! ### Our world and our policies inside LML -/

section World

variable {S A : Type*} [Fintype S] [Fintype A]
  [MeasurableSpace S] [MeasurableSingletonClass S] [MeasurableSpace A] [MeasurableSingletonClass A]

namespace TimeVaryingMDP

variable (M : TimeVaryingMDP S A)

/-- The transition kernel at time `k`, from the current state and action to the next state. -/
def transKernel (k : ℕ) : Kernel (S × A) S :=
  Kernel.mk (fun sa => (pmfOfVec (M.P k sa.1 sa.2) (M.P_nonneg k sa.1 sa.2)
    (M.P_sum k sa.1 sa.2)).toMeasure) Measurable.of_discrete

instance (k : ℕ) : IsMarkovKernel (M.transKernel k) :=
  ⟨fun _ => by simp only [transKernel, Kernel.coe_mk]; infer_instance⟩

/-- The observation kernels of the environment. At time `0` the state is `s₀`, and at time
`k + 1` it is drawn from `P_k` given the state and the action of the last round. -/
def obsKernel (s₀ : S) : (n : ℕ) → Kernel (Hist S A ℝ n) S
  | 0 => Kernel.const _ (Measure.dirac s₀)
  | k + 1 => (M.transKernel k).comap
      (fun h : Hist S A ℝ (k + 1) => ((h (Fin.last k)).obs, (h (Fin.last k)).action))
      (by fun_prop)

instance (s₀ : S) (n : ℕ) : IsMarkovKernel (M.obsKernel s₀ n) := by
  cases n <;> simp only [obsKernel] <;> infer_instance

/-- The feedback kernels of the environment. The feedback of a round is its reward. -/
def feedbackKernel (n : ℕ) : Kernel ((Hist S A ℝ n × S) × A) ℝ :=
  Kernel.deterministic (fun x => M.r n x.1.2 x.2)
    (Measurable.comp (g := fun sa : S × A => M.r n sa.1 sa.2)
      (f := fun x : (Hist S A ℝ n × S) × A => (x.1.2, x.2))
      Measurable.of_discrete (by fun_prop))

instance (n : ℕ) : IsMarkovKernel (M.feedbackKernel n) := by
  unfold feedbackKernel
  infer_instance

/-- **D15. Our world as an LML environment.**

In words. The first state is always `s₀`. After that, the next state is drawn from `P_n` given
the state and the action of the last round, and the feedback of every round is its reward.

Formula. `O_0 = s₀`, `O_{n+1} ~ P_n(· | O_n, A_n)` and `Y_n = r_n(O_n, A_n)`.

Source. Slides 37 and 38 of Lecture 1, the agent and the environment. LML's bandit
environments are built the same way. -/
def toEnvironment (s₀ : S) : Environment S A ℝ where
  obs := M.obsKernel s₀
  feedback := M.feedbackKernel
  isMarkovKernel_obs _ := inferInstance
  isMarkovKernel_feedback _ := inferInstance

theorem toEnvironment_obs (s₀ : S) (n : ℕ) : (M.toEnvironment s₀).obs n = M.obsKernel s₀ n :=
  rfl

theorem toEnvironment_feedback (s₀ : S) (n : ℕ) :
    (M.toEnvironment s₀).feedback n = M.feedbackKernel n :=
  rfl

end TimeVaryingMDP

namespace HistoryPolicy

variable (π : HistoryPolicy S A)

/-- The action kernel at time `n`, from the earlier states and actions and the current state to
the action. -/
def actionKernel (n : ℕ) : Kernel ((Fin n → S × A) × S) A :=
  Kernel.mk (fun x => (pmfOfVec (π.prob n x.1 x.2) (π.nonneg n x.1 x.2)
    (π.sum_eq_one n x.1 x.2)).toMeasure) Measurable.of_discrete

instance (n : ℕ) : IsMarkovKernel (π.actionKernel n) :=
  ⟨fun _ => by simp only [actionKernel, Kernel.coe_mk]; infer_instance⟩

/-- **D16. Our policy as an LML algorithm.**

In words. The algorithm plays each action with the probability that the policy gives, after the
earlier states and actions, read from the earlier rounds without their rewards, and the current
state.

Formula. `A_n ~ π_n(· | (O_0, A_0), …, (O_{n-1}, A_{n-1}), O_n)`.

Source. Slide 58 of Lecture 1, policies that use the history. -/
def toAlgorithm : Algorithm S A ℝ where
  policy n := (π.actionKernel n).comap
    (fun x : Hist S A ℝ n × S => (fun i => ((x.1 i).obs, (x.1 i).action), x.2)) (by fun_prop)
  isMarkovKernel_policy _ := inferInstance

theorem toAlgorithm_policy_apply (n : ℕ) (h : Hist S A ℝ n) (s : S) :
    π.toAlgorithm.policy n (h, s) = π.actionKernel n (histPairs h, s) :=
  rfl

end HistoryPolicy

end World

end Learning
