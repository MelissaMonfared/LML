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

Step 2 defines the probability of each history and the state and state-action marginals (D12),
and proves that the world is Markov (L19) and that the marginals are probabilities (L18).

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

/-! ## Part B. History probabilities and marginals -/

section Histories

variable {S A : Type*} [Fintype S] [Fintype A]

/-- A history of length `t + 1` is a history of length `t` followed by one more pair. -/
def histSplit (t : ℕ) : (Fin (t + 1) → S × A) ≃ (Fin t → S × A) × (S × A) where
  toFun h := (Fin.init h, h (Fin.last t))
  invFun p := Fin.snoc (α := fun _ => S × A) p.1 p.2
  left_inv h := Fin.snoc_init_self h
  right_inv p := by simp

/-- Summing over histories of length `t + 1` means summing over histories of length `t`, then
over the last state and the last action. -/
theorem sum_hist_succ (t : ℕ) (F : (Fin (t + 1) → S × A) → ℝ) :
    ∑ h : Fin (t + 1) → S × A, F h =
      ∑ past : Fin t → S × A, ∑ s, ∑ a, F (Fin.snoc (α := fun _ => S × A) past (s, a)) := by
  rw [← Equiv.sum_comp (histSplit t).symm F, Fintype.sum_prod_type]
  exact Finset.sum_congr rfl fun past _ => Fintype.sum_prod_type _

namespace TimeVaryingMDP

/-- One move of the world keeps the total probability. -/
theorem sum_mul_P (M : TimeVaryingMDP S A) (t : ℕ) (f : S → A → ℝ) :
    ∑ s', ∑ s, ∑ a, f s a * M.P t s a s' = ∑ s, ∑ a, f s a := by
  conv_lhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  conv_lhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [← Finset.mul_sum, M.P_sum, mul_one]

variable [DecidableEq S]

/-- **D12. The probability of a history.**

In words. The probability that a run which starts in `s₀` and follows `π` goes through the
earlier pairs `past` and is in state `s` at time `t`. It is the product of the probabilities of
each step, one choice of action by the policy and one move of the world.

Formula. `Pr^π_{s₀}(h_t) = ∏_{i < t} π_i(a_i | h_i) P_i(s_{i+1} | s_i, a_i)` for histories that
start in `s₀`, and `0` otherwise. In Lean it is built by recursion on `t`, splitting off the
last pair.

Source. Slide 70, equation (1). The book uses the same probabilities in Lemma 1.6. -/
def histProb (M : TimeVaryingMDP S A) (π : HistoryPolicy S A) (s₀ : S) :
    (t : ℕ) → (Fin t → S × A) → S → ℝ
  | 0, _, s => if s = s₀ then 1 else 0
  | t + 1, h, s =>
      histProb M π s₀ t (Fin.init h) (h (Fin.last t)).1 *
        π.prob t (Fin.init h) (h (Fin.last t)).1 (h (Fin.last t)).2 *
        M.P t (h (Fin.last t)).1 (h (Fin.last t)).2 s

/-- **D12. The state-action marginal.**

In words. The probability that at time `t` the run is in state `s` and plays action `a`.

Formula. `p^π_t(s, a) = Pr^π_{s₀}(S_t = s, A_t = a)`, the sum over histories that end in `s`
of `Pr^π_{s₀}(h_t) π_t(a | h_t)`.

Source. Slide 70, the probabilities `Pr^π(A_t = a, S_t = s' | S_0 = s)` of Step 1. -/
def occ (M : TimeVaryingMDP S A) (π : HistoryPolicy S A) (s₀ : S) (t : ℕ) (s : S) (a : A) :
    ℝ :=
  ∑ past : Fin t → S × A, M.histProb π s₀ t past s * π.prob t past s a

/-- **D12. The state marginal.**

In words. The probability that at time `t` the run is in state `s`.

Formula. `Pr^π_{s₀}(S_t = s)`, the sum of `Pr^π_{s₀}(h_t)` over histories that end in `s`.

Source. Slide 70. -/
def stateProb (M : TimeVaryingMDP S A) (π : HistoryPolicy S A) (s₀ : S) (t : ℕ) (s : S) : ℝ :=
  ∑ past : Fin t → S × A, M.histProb π s₀ t past s

variable (M : TimeVaryingMDP S A) (π : HistoryPolicy S A) (s₀ : S)

/-- **L18.** History probabilities are never negative. -/
theorem histProb_nonneg (t : ℕ) (past : Fin t → S × A) (s : S) :
    0 ≤ M.histProb π s₀ t past s := by
  induction t generalizing s with
  | zero =>
    rw [histProb]
    split_ifs <;> norm_num
  | succ t ih =>
    rw [histProb]
    exact mul_nonneg (mul_nonneg (ih _ _) (π.nonneg _ _ _ _)) (M.P_nonneg _ _ _ _)

/-- **L18.** The state-action marginals are never negative. -/
theorem occ_nonneg (t : ℕ) (s : S) (a : A) : 0 ≤ M.occ π s₀ t s a :=
  Finset.sum_nonneg fun past _ =>
    mul_nonneg (M.histProb_nonneg π s₀ t past s) (π.nonneg t past s a)

/-- **L18.** The state marginals are never negative. -/
theorem stateProb_nonneg (t : ℕ) (s : S) : 0 ≤ M.stateProb π s₀ t s :=
  Finset.sum_nonneg fun past _ => M.histProb_nonneg π s₀ t past s

/-- At time `0` the run is in `s₀` for sure. -/
theorem stateProb_zero (s : S) : M.stateProb π s₀ 0 s = if s = s₀ then 1 else 0 := by
  simp [stateProb, histProb]

/-- Summing the state-action marginal over actions gives the state marginal. -/
theorem sum_occ_eq_stateProb (t : ℕ) (s : S) :
    ∑ a, M.occ π s₀ t s a = M.stateProb π s₀ t s := by
  simp only [occ, stateProb]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun past _ => ?_
  rw [← Finset.mul_sum, π.sum_eq_one, mul_one]

/-- **L19. The world is Markov.**

In words. Whatever the policy remembers, the state at time `t + 1` depends only on the state
and the action at time `t`.

Formula. `Pr^π_{s₀}(S_{t+1} = s') = ∑_{s, a} p^π_t(s, a) P_t(s' | s, a)` for every policy that
remembers the past.

Source. Slide 70, the step that uses the Markov assumption. -/
theorem stateProb_succ (t : ℕ) (s' : S) :
    M.stateProb π s₀ (t + 1) s' = ∑ s, ∑ a, M.occ π s₀ t s a * M.P t s a s' := by
  simp only [stateProb, occ, Finset.sum_mul]
  rw [sum_hist_succ]
  simp only [histProb, Fin.init_snoc, Fin.snoc_last]
  conv_lhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Finset.sum_comm]

/-- **L18. The marginals are probabilities.**

In words. At every time the probabilities of being in each state add up to one, and so do
the probabilities of each state and action.

Formula. `∑_s Pr^π_{s₀}(S_t = s) = 1` and `∑_{s, a} p^π_t(s, a) = 1`.

Source. Needed for the values of slides 62 to 64 to be finite. -/
theorem sum_stateProb (t : ℕ) : ∑ s, M.stateProb π s₀ t s = 1 := by
  induction t with
  | zero => simp [stateProb, histProb]
  | succ t ih =>
    simp only [M.stateProb_succ π s₀ t]
    rw [M.sum_mul_P t (M.occ π s₀ t)]
    simp only [M.sum_occ_eq_stateProb π s₀ t]
    exact ih

/-- **L18.** The state-action marginals add up to one. -/
theorem sum_occ (t : ℕ) : ∑ s, ∑ a, M.occ π s₀ t s a = 1 := by
  simp only [M.sum_occ_eq_stateProb π s₀ t]
  exact M.sum_stateProb π s₀ t

end TimeVaryingMDP

end Histories

end Learning
