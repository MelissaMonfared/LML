/-
Copyright (c) 2026. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Melissa Monfared
-/
import LeanMachineLearning.ReinforcementLearning.MDP.Discounted.Planning

/-!
# What the optimal policy is, and what it looks like

Goal 0 of the RL plan. It formalizes Section 3 of Lecture 1 of Chengchun Shi's RL short
course, the existence of an optimal stationary policy in an MDP and of an optimal Markov
policy in a world that changes over time. This file grows one step at a time, like the others.

Step 1 defines a world whose transitions and rewards change over time (D10) and three kinds of
policies, those that remember the past, Markov policies and stationary policies (D11).

Every definition and result has a comment in three parts, in words, as a formula, and its
source. Slides are those of Lecture 1. The book is Agarwal, Brantley, Jiang, Kakade and Sun,
*Reinforcement Learning Theory and Algorithms*, draft of 27 June 2026. Puterman is
*Markov Decision Processes, Discrete Stochastic Dynamic Programming* (2014). Labels such as
D10 refer to the goal 0 blueprint.
-/

set_option linter.unusedSectionVars false

open scoped NNReal

noncomputable section

namespace Learning

/-! ## Part A. Worlds and policies -/

/-- **D10. A world that changes over time.**

In words. At every time the world has its own transition probabilities and rewards. The
discount factor stays the same, and one number `R` bounds the rewards at all times.

Formula. Transitions `P_t(s' | s, a)`, rewards `r_t(s, a)` with `|r_t(s, a)| ≤ R`, and a
discount `0 ≤ γ < 1`. An ordinary MDP is the case `P_t = P` and `r_t = r` for every `t`.

Source. Slide 45, time-varying MDPs. Slide 73 leaves the bound on rewards implicit. -/
structure TimeVaryingMDP (S A : Type*) [Fintype S] where
  /-- `P t s a s'` is the probability of moving to `s'` after playing `a` in `s` at time `t`. -/
  P : ℕ → S → A → S → ℝ
  P_nonneg : ∀ t s a s', 0 ≤ P t s a s'
  P_sum : ∀ t s a, ∑ s', P t s a s' = 1
  /-- `r t s a` is the reward for playing `a` in `s` at time `t`. -/
  r : ℕ → S → A → ℝ
  /-- One bound for the rewards at all times. -/
  R : ℝ
  abs_r_le : ∀ t s a, |r t s a| ≤ R
  /-- The discount factor. -/
  γ : ℝ≥0
  γ_lt_one : γ < 1

/-- **D11. A policy that remembers the past.**

In words. At time `t` the policy sees the whole history, the earlier states and actions and
the current state, and gives a probability to every action.

Formula. A history is `h_t = (s_0, a_0, …, s_{t-1}, a_{t-1}, s_t)` and the policy gives a
probability vector `π_t(· | h_t)`. In Lean the earlier pairs are `past : Fin t → S × A` and
the current state is `s`.

Source. Slide 58, the class HR of history-dependent randomized policies. -/
structure HistoryPolicy (S A : Type*) [Fintype A] where
  /-- `prob t past s a` is the probability of playing `a` at time `t` in state `s`, after the
  earlier pairs `past`. -/
  prob : (t : ℕ) → (Fin t → S × A) → S → A → ℝ
  nonneg : ∀ t past s a, 0 ≤ prob t past s a
  sum_eq_one : ∀ t past s, ∑ a, prob t past s a = 1

/-- **D11. A Markov policy.**

In words. The policy looks only at the time and the current state, never at earlier ones.

Formula. `π_t(a | h_t) = μ_t(a | s_t)`.

Source. Slide 58, the class MR of Markov randomized policies. -/
structure MarkovPolicy (S A : Type*) [Fintype A] where
  /-- `prob t s a` is the probability of playing `a` in state `s` at time `t`. -/
  prob : ℕ → S → A → ℝ
  nonneg : ∀ t s a, 0 ≤ prob t s a
  sum_eq_one : ∀ t s, ∑ a, prob t s a = 1

section Policies

variable {S A : Type*} [Fintype A]

/-- **D11.** A Markov policy, seen as a policy that remembers the past but ignores it.
Slide 58, MR inside HR. -/
def MarkovPolicy.toHistory (μ : MarkovPolicy S A) : HistoryPolicy S A where
  prob t _ s a := μ.prob t s a
  nonneg t _ s a := μ.nonneg t s a
  sum_eq_one t _ s := μ.sum_eq_one t s

/-- **D11.** A stationary policy, seen as a Markov policy that is the same at every time.
Slide 58, SR inside MR. -/
def StationaryPolicy.toMarkov (π : StationaryPolicy S A) : MarkovPolicy S A where
  prob _ := π.prob
  nonneg _ := π.nonneg
  sum_eq_one _ := π.sum_eq_one

@[simp]
theorem MarkovPolicy.toHistory_prob (μ : MarkovPolicy S A) (t : ℕ) (past : Fin t → S × A)
    (s : S) (a : A) : μ.toHistory.prob t past s a = μ.prob t s a := rfl

@[simp]
theorem StationaryPolicy.toMarkov_prob (π : StationaryPolicy S A) (t : ℕ) (s : S) (a : A) :
    π.toMarkov.prob t s a = π.prob s a := rfl

end Policies

section Worlds

variable {S A : Type*} [Fintype S] [Fintype A]

/-- **D10.** An ordinary MDP, seen as a world that does not change over time. The bound on
rewards is the largest reward in absolute value, `‖r‖`. -/
def FiniteMDP.toTimeVarying (M : FiniteMDP S A) : TimeVaryingMDP S A where
  P _ := M.P
  P_nonneg _ := M.P_nonneg
  P_sum _ := M.P_sum
  r _ := M.r
  R := ‖M.r‖
  abs_r_le _ s a :=
    calc |M.r s a| = ‖M.r s a‖ := (Real.norm_eq_abs _).symm
      _ ≤ ‖M.r s‖ := norm_le_pi_norm (M.r s) a
      _ ≤ ‖M.r‖ := norm_le_pi_norm M.r s
  γ := M.γ
  γ_lt_one := M.γ_lt_one

@[simp]
theorem FiniteMDP.toTimeVarying_P (M : FiniteMDP S A) (t : ℕ) : M.toTimeVarying.P t = M.P :=
  rfl

@[simp]
theorem FiniteMDP.toTimeVarying_r (M : FiniteMDP S A) (t : ℕ) : M.toTimeVarying.r t = M.r :=
  rfl

@[simp]
theorem FiniteMDP.toTimeVarying_γ (M : FiniteMDP S A) : M.toTimeVarying.γ = M.γ := rfl

end Worlds

end Learning
