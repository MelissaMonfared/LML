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

Step 3 proves Step 1 of the lecture. Every policy that remembers the past has a Markov policy
with the same probabilities of each state and action at every time (L20, T7).

Step 4 defines the value of any policy (D13) and proves looking ahead (L21), the link with
goal 1 (L23), Step 2 of the lecture (L22) and Theorem A, that an optimal stationary policy
exists among all policies (T8).

Step 5 builds the optimal values of a world that changes over time with Banach's fixed point
(L24, D14), proves Theorem B, that an optimal Markov policy exists (T9), and shows that it gives
back Theorem A when nothing changes over time (L25).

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

omit [Fintype A] in
/-- The discount factor is nonnegative as a real number. -/
theorem gamma_nonneg (M : TimeVaryingMDP S A) : (0 : ℝ) ≤ M.γ := NNReal.coe_nonneg _

omit [Fintype A] in
/-- The discount factor is below one as a real number. -/
theorem gamma_lt_one (M : TimeVaryingMDP S A) : (M.γ : ℝ) < 1 := by exact_mod_cast M.γ_lt_one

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

/-! ## Part C. Step 1 of the lecture, Markov policies are enough -/

section StepOne

variable {S A : Type*} [Fintype S] [Fintype A] [DecidableEq S]

namespace TimeVaryingMDP

variable (M : TimeVaryingMDP S A) (π : HistoryPolicy S A) (s₀ : S)

/-- **L20. The marginals of a Markov policy.**

In words. A Markov policy looks only at the time and the current state, so the chance of each
action does not depend on how the run got there.

Formula. `p^μ_t(s, a) = Pr^μ_{s₀}(S_t = s) μ_t(a | s)`.

Source. The step on slide 70 where the Markov policy is compared with `π`. -/
theorem occ_markov (μ : MarkovPolicy S A) (t : ℕ) (s : S) (a : A) :
    M.occ μ.toHistory s₀ t s a = M.stateProb μ.toHistory s₀ t s * μ.prob t s a := by
  simp only [occ, stateProb, MarkovPolicy.toHistory_prob, Finset.sum_mul]

/-- The probability of a state and an action is at most the probability of the state. -/
theorem occ_le_stateProb (t : ℕ) (s : S) (a : A) :
    M.occ π s₀ t s a ≤ M.stateProb π s₀ t s := by
  rw [← M.sum_occ_eq_stateProb π s₀ t s]
  exact Finset.single_le_sum (fun a' _ => M.occ_nonneg π s₀ t s a') (Finset.mem_univ a)

variable [Nonempty A]

/-- The probabilities of the Markov policy of Step 1. In state `s` at time `t` it plays `a`
with probability `p^π_t(s, a) / Pr^π_{s₀}(S_t = s)`, and uniformly where the run never reaches
`s` at time `t`. -/
def markovProb (t : ℕ) (s : S) (a : A) : ℝ :=
  if M.stateProb π s₀ t s = 0 then (Fintype.card A : ℝ)⁻¹
  else M.occ π s₀ t s a / M.stateProb π s₀ t s

theorem markovProb_nonneg (t : ℕ) (s : S) (a : A) : 0 ≤ M.markovProb π s₀ t s a := by
  unfold markovProb
  split_ifs
  · positivity
  · exact div_nonneg (M.occ_nonneg π s₀ t s a) (M.stateProb_nonneg π s₀ t s)

theorem sum_markovProb (t : ℕ) (s : S) : ∑ a, M.markovProb π s₀ t s a = 1 := by
  unfold markovProb
  by_cases h : M.stateProb π s₀ t s = 0
  · simp only [ite_eq_left h, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    exact mul_inv_cancel₀ (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)
  · simp only [ite_eq_right h]
    rw [← Finset.sum_div, M.sum_occ_eq_stateProb π s₀ t s, div_self h]

/-- **T7.** The Markov policy of Step 1. At time `t` in state `s` it plays each action with the
probability that `π` plays it, given that the run is in `s` at time `t`. Slide 70. -/
def markovOf : MarkovPolicy S A where
  prob := M.markovProb π s₀
  nonneg := M.markovProb_nonneg π s₀
  sum_eq_one := M.sum_markovProb π s₀

@[simp]
theorem markovOf_prob (t : ℕ) (s : S) (a : A) :
    (M.markovOf π s₀).prob t s a = M.markovProb π s₀ t s a := rfl

/-- The state probability times the Markov probability gives back the state-action
probability of `π`. -/
theorem stateProb_mul_markovProb (t : ℕ) (s : S) (a : A) :
    M.stateProb π s₀ t s * M.markovProb π s₀ t s a = M.occ π s₀ t s a := by
  unfold markovProb
  split_ifs with h
  · rw [h, zero_mul]
    exact (le_antisymm ((M.occ_le_stateProb π s₀ t s a).trans h.le)
      (M.occ_nonneg π s₀ t s a)).symm
  · exact mul_div_cancel₀ _ h

/-- The Markov policy of Step 1 is in each state with the same probability as `π`, at every
time. -/
theorem stateProb_markovOf (t : ℕ) (s : S) :
    M.stateProb (M.markovOf π s₀).toHistory s₀ t s = M.stateProb π s₀ t s := by
  induction t generalizing s with
  | zero => rw [stateProb_zero, stateProb_zero]
  | succ t ih =>
    rw [stateProb_succ, stateProb_succ]
    refine Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun a _ => ?_
    rw [occ_markov, ih, markovOf_prob, M.stateProb_mul_markovProb π s₀ t s' a]

/-- **T7. Step 1, Markov policies are enough.**

In words. For every policy that remembers the past and every starting state, the Markov policy
of Step 1 produces exactly the same probabilities of each state and action at every time.

Formula. `p^μ_t(s, a) = p^π_t(s, a)` for all `t`, `s` and `a`, where
`μ_t(a | s) = p^π_t(s, a) / Pr^π_{s₀}(S_t = s)`.

Source. Slide 70, Step 1, and Puterman Theorem 5.5.1. The book does not state it. -/
theorem occ_markovOf (t : ℕ) (s : S) (a : A) :
    M.occ (M.markovOf π s₀).toHistory s₀ t s a = M.occ π s₀ t s a := by
  rw [occ_markov, stateProb_markovOf, markovOf_prob, stateProb_mul_markovProb]

/-- **T7.** The same statement as on the slide, with “there exists a Markov policy”. -/
theorem exists_markov_occ_eq :
    ∃ μ : MarkovPolicy S A, ∀ t s a, M.occ μ.toHistory s₀ t s a = M.occ π s₀ t s a :=
  ⟨M.markovOf π s₀, M.occ_markovOf π s₀⟩

end TimeVaryingMDP

end StepOne

/-! ## Part D. The value of any policy, and looking ahead -/

section Values

open Filter Topology

variable {S A : Type*} [Fintype S] [Fintype A] [DecidableEq S]

namespace TimeVaryingMDP

variable (M : TimeVaryingMDP S A) (π : HistoryPolicy S A) (s₀ : S)

/-- The expected reward at time `t`, `E^π_{s₀}[r_t(S_t, A_t)]`. -/
def expReward (t : ℕ) : ℝ := ∑ s, ∑ a, M.occ π s₀ t s a * M.r t s a

/-- **D13. The value of any policy.**

In words. The expected sum of all future rewards, each one discounted by `γ` for every step of
waiting. It is defined for every policy, including those that remember the past.

Formula. `V^π(s₀) = ∑_t γ^t E^π_{s₀}[r_t(S_t, A_t)] = ∑_t γ^t ∑_{s, a} p^π_t(s, a) r_t(s, a)`.

Source. Slides 62 to 64, `V^π(s) = E^π[∑_i γ^i R_{i+t} | S_t = s]`, with the expectation taken
inside the sum, which is allowed because the rewards are bounded. -/
def histValue : ℝ := ∑' t, (M.γ : ℝ) ^ t * M.expReward π s₀ t

/-- **L18.** The expected reward at each time is bounded by `R`. -/
theorem abs_expReward_le (t : ℕ) : |M.expReward π s₀ t| ≤ M.R := by
  unfold expReward
  calc |∑ s, ∑ a, M.occ π s₀ t s a * M.r t s a|
      ≤ ∑ s, |∑ a, M.occ π s₀ t s a * M.r t s a| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ s, ∑ a, |M.occ π s₀ t s a * M.r t s a| :=
        Finset.sum_le_sum fun s _ => Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ s, ∑ a, M.occ π s₀ t s a * M.R := by
        refine Finset.sum_le_sum fun s _ => Finset.sum_le_sum fun a _ => ?_
        rw [abs_mul, abs_of_nonneg (M.occ_nonneg π s₀ t s a)]
        exact mul_le_mul_of_nonneg_left (M.abs_r_le t s a) (M.occ_nonneg π s₀ t s a)
    _ = M.R := by simp only [← Finset.sum_mul, M.sum_occ π s₀ t, one_mul]

/-- **L18.** The series that defines the value converges. -/
theorem summable_value : Summable fun t => (M.γ : ℝ) ^ t * M.expReward π s₀ t := by
  refine Summable.of_norm_bounded
    ((summable_geometric_of_lt_one M.gamma_nonneg M.gamma_lt_one).mul_right M.R) fun t => ?_
  change ‖(M.γ : ℝ) ^ t * M.expReward π s₀ t‖ ≤ (M.γ : ℝ) ^ t * M.R
  rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (pow_nonneg M.gamma_nonneg t)]
  exact mul_le_mul_of_nonneg_left (M.abs_expReward_le π s₀ t) (pow_nonneg M.gamma_nonneg t)

/-- **T7.** The Markov policy of Step 1 has the same value as `π`. -/
theorem histValue_markovOf [Nonempty A] :
    M.histValue (M.markovOf π s₀).toHistory s₀ = M.histValue π s₀ := by
  simp only [histValue, expReward, M.occ_markovOf π s₀]

/-- **T7.** For values, Markov policies are enough. -/
theorem exists_markov_histValue_eq [Nonempty A] :
    ∃ μ : MarkovPolicy S A, M.histValue μ.toHistory s₀ = M.histValue π s₀ :=
  ⟨M.markovOf π s₀, M.histValue_markovOf π s₀⟩

/-- The expected value of `ν` one step later, written through the marginals of this step. -/
theorem sum_stateProb_succ_mul (t : ℕ) (ν : S → ℝ) :
    ∑ s', M.stateProb π s₀ (t + 1) s' * ν s' =
      ∑ s, ∑ a, M.occ π s₀ t s a * ∑ s', M.P t s a s' * ν s' := by
  simp only [M.stateProb_succ π s₀ t, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  conv_lhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Finset.sum_comm]

/-- The reward now plus the discounted value one step later, in one sum. -/
theorem expReward_add_lookahead (t : ℕ) (ν : S → ℝ) :
    M.expReward π s₀ t + (M.γ : ℝ) * ∑ s', M.stateProb π s₀ (t + 1) s' * ν s' =
      ∑ s, ∑ a, M.occ π s₀ t s a * (M.r t s a + (M.γ : ℝ) * ∑ s', M.P t s a s' * ν s') := by
  rw [M.sum_stateProb_succ_mul π s₀ t ν, expReward, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun a _ => ?_
  ring

/-- One step of looking ahead, for a function that is at least every one-step lookahead. -/
theorem lookahead_step_le (ν : ℕ → S → ℝ)
    (hν : ∀ t s a, M.r t s a + (M.γ : ℝ) * ∑ s', M.P t s a s' * ν (t + 1) s' ≤ ν t s)
    (n : ℕ) :
    M.expReward π s₀ n + (M.γ : ℝ) * ∑ s, M.stateProb π s₀ (n + 1) s * ν (n + 1) s ≤
      ∑ s, M.stateProb π s₀ n s * ν n s := by
  rw [M.expReward_add_lookahead π s₀ n (ν (n + 1))]
  calc ∑ s, ∑ a, M.occ π s₀ n s a *
        (M.r n s a + (M.γ : ℝ) * ∑ s', M.P n s a s' * ν (n + 1) s')
      ≤ ∑ s, ∑ a, M.occ π s₀ n s a * ν n s :=
        Finset.sum_le_sum fun s _ => Finset.sum_le_sum fun a _ =>
          mul_le_mul_of_nonneg_left (hν n s a) (M.occ_nonneg π s₀ n s a)
    _ = ∑ s, M.stateProb π s₀ n s * ν n s := by
        refine Finset.sum_congr rfl fun s _ => ?_
        rw [← Finset.sum_mul, M.sum_occ_eq_stateProb π s₀ n s]

/-- **L21. Looking ahead.**

In words. If a function is at least as large as every one-step lookahead, then it is at least
the reward collected in the first `n` steps plus what it promises after them, for every policy.

Formula. If `ν_t(s) ≥ r_t(s, a) + γ ∑_{s'} P_t(s' | s, a) ν_{t+1}(s')` for all `t`, `s` and `a`,
then `ν_0(s₀) ≥ ∑_{t < n} γ^t E^π[r_t(S_t, A_t)] + γ^n E^π[ν_n(S_n)]`.

Source. Slide 71, “by iteratively applying the inequality”. -/
theorem lookahead_le (ν : ℕ → S → ℝ)
    (hν : ∀ t s a, M.r t s a + (M.γ : ℝ) * ∑ s', M.P t s a s' * ν (t + 1) s' ≤ ν t s)
    (n : ℕ) :
    ∑ t ∈ Finset.range n, (M.γ : ℝ) ^ t * M.expReward π s₀ t +
      (M.γ : ℝ) ^ n * ∑ s, M.stateProb π s₀ n s * ν n s ≤ ν 0 s₀ := by
  induction n with
  | zero => simp [M.stateProb_zero π s₀]
  | succ n ih =>
    have key : (M.γ : ℝ) ^ n * M.expReward π s₀ n +
        (M.γ : ℝ) ^ (n + 1) * ∑ s, M.stateProb π s₀ (n + 1) s * ν (n + 1) s ≤
        (M.γ : ℝ) ^ n * ∑ s, M.stateProb π s₀ n s * ν n s := by
      have h := mul_le_mul_of_nonneg_left (M.lookahead_step_le π s₀ ν hν n)
        (pow_nonneg M.gamma_nonneg n)
      calc (M.γ : ℝ) ^ n * M.expReward π s₀ n +
            (M.γ : ℝ) ^ (n + 1) * ∑ s, M.stateProb π s₀ (n + 1) s * ν (n + 1) s
          = (M.γ : ℝ) ^ n * (M.expReward π s₀ n +
            (M.γ : ℝ) * ∑ s, M.stateProb π s₀ (n + 1) s * ν (n + 1) s) := by ring
        _ ≤ (M.γ : ℝ) ^ n * ∑ s, M.stateProb π s₀ n s * ν n s := h
    rw [Finset.sum_range_succ]
    linarith [ih, key]

/-- One step of looking ahead with equality, for a Markov policy and its own Bellman equation. -/
theorem lookahead_step_eq (μ : MarkovPolicy S A) (ν : ℕ → S → ℝ)
    (hν : ∀ t s, ν t s =
      ∑ a, μ.prob t s a * (M.r t s a + (M.γ : ℝ) * ∑ s', M.P t s a s' * ν (t + 1) s'))
    (n : ℕ) :
    M.expReward μ.toHistory s₀ n +
        (M.γ : ℝ) * ∑ s, M.stateProb μ.toHistory s₀ (n + 1) s * ν (n + 1) s =
      ∑ s, M.stateProb μ.toHistory s₀ n s * ν n s := by
  rw [M.expReward_add_lookahead μ.toHistory s₀ n (ν (n + 1))]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [hν n s, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [M.occ_markov s₀ μ n s a, mul_assoc]

/-- **L21.** Looking ahead with equality, for a Markov policy and its own Bellman equation. -/
theorem lookahead_eq (μ : MarkovPolicy S A) (ν : ℕ → S → ℝ)
    (hν : ∀ t s, ν t s =
      ∑ a, μ.prob t s a * (M.r t s a + (M.γ : ℝ) * ∑ s', M.P t s a s' * ν (t + 1) s'))
    (n : ℕ) :
    ∑ t ∈ Finset.range n, (M.γ : ℝ) ^ t * M.expReward μ.toHistory s₀ t +
      (M.γ : ℝ) ^ n * ∑ s, M.stateProb μ.toHistory s₀ n s * ν n s = ν 0 s₀ := by
  induction n with
  | zero => simp [M.stateProb_zero μ.toHistory s₀]
  | succ n ih =>
    have key : (M.γ : ℝ) ^ n * M.expReward μ.toHistory s₀ n +
        (M.γ : ℝ) ^ (n + 1) * ∑ s, M.stateProb μ.toHistory s₀ (n + 1) s * ν (n + 1) s =
        (M.γ : ℝ) ^ n * ∑ s, M.stateProb μ.toHistory s₀ n s * ν n s := by
      rw [← M.lookahead_step_eq s₀ μ ν hν n]
      ring
    rw [Finset.sum_range_succ]
    linear_combination ih + key

/-- What a bounded function promises after `n` steps vanishes as `n` grows. -/
theorem tendsto_lookahead_tail (ν : ℕ → S → ℝ) (B : ℝ) (hB : ∀ t s, |ν t s| ≤ B) :
    Tendsto (fun n => (M.γ : ℝ) ^ n * ∑ s, M.stateProb π s₀ n s * ν n s) atTop (𝓝 0) := by
  have hpow : Tendsto (fun n => (M.γ : ℝ) ^ n * B) atTop (𝓝 0) := by
    simpa using
      (tendsto_pow_atTop_nhds_zero_of_lt_one M.gamma_nonneg M.gamma_lt_one).mul_const B
  refine squeeze_zero_norm (fun n => ?_) hpow
  change ‖(M.γ : ℝ) ^ n * ∑ s, M.stateProb π s₀ n s * ν n s‖ ≤ (M.γ : ℝ) ^ n * B
  rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (pow_nonneg M.gamma_nonneg n)]
  refine mul_le_mul_of_nonneg_left ?_ (pow_nonneg M.gamma_nonneg n)
  calc |∑ s, M.stateProb π s₀ n s * ν n s|
      ≤ ∑ s, |M.stateProb π s₀ n s * ν n s| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ s, M.stateProb π s₀ n s * B := by
        refine Finset.sum_le_sum fun s _ => ?_
        rw [abs_mul, abs_of_nonneg (M.stateProb_nonneg π s₀ n s)]
        exact mul_le_mul_of_nonneg_left (hB n s) (M.stateProb_nonneg π s₀ n s)
    _ = B := by rw [← Finset.sum_mul, M.sum_stateProb π s₀ n, one_mul]

/-- **L21.** If a bounded function is at least every one-step lookahead, then it is at least the
value of every policy, including those that remember the past. Slide 71. -/
theorem histValue_le_of_lookahead (ν : ℕ → S → ℝ) (B : ℝ) (hB : ∀ t s, |ν t s| ≤ B)
    (hν : ∀ t s a, M.r t s a + (M.γ : ℝ) * ∑ s', M.P t s a s' * ν (t + 1) s' ≤ ν t s) :
    M.histValue π s₀ ≤ ν 0 s₀ := by
  have hlim := ((M.summable_value π s₀).hasSum.tendsto_sum_nat).add
    (M.tendsto_lookahead_tail π s₀ ν B hB)
  rw [add_zero] at hlim
  exact le_of_tendsto' hlim fun n => M.lookahead_le π s₀ ν hν n

/-- **L21.** A bounded solution of the Bellman equation of a Markov policy is its value. -/
theorem histValue_eq_of_lookahead (μ : MarkovPolicy S A) (ν : ℕ → S → ℝ) (B : ℝ)
    (hB : ∀ t s, |ν t s| ≤ B)
    (hν : ∀ t s, ν t s =
      ∑ a, μ.prob t s a * (M.r t s a + (M.γ : ℝ) * ∑ s', M.P t s a s' * ν (t + 1) s')) :
    M.histValue μ.toHistory s₀ = ν 0 s₀ := by
  have hlim := ((M.summable_value μ.toHistory s₀).hasSum.tendsto_sum_nat).add
    (M.tendsto_lookahead_tail μ.toHistory s₀ ν B hB)
  rw [add_zero] at hlim
  exact tendsto_nhds_unique (hlim.congr fun n => M.lookahead_eq s₀ μ ν hν n) tendsto_const_nhds

end TimeVaryingMDP

end Values

/-! ## Part E. Theorem A, an optimal stationary policy exists -/

section TheoremA

variable {S A : Type*} [Fintype S] [Fintype A] [Nonempty A]

namespace FiniteMDP

variable (M : FiniteMDP S A)

/-- The Bellman equation of a stationary policy, written with its probabilities. -/
theorem value_eq_sum (π : StationaryPolicy S A) (s : S) :
    M.value π s =
      ∑ a, π.prob s a * (M.r s a + (M.γ : ℝ) * ∑ s', M.P s a s' * M.value π s') := by
  have hQ : ∀ a, M.qValue π s a = M.r s a + (M.γ : ℝ) * ∑ s', M.P s a s' * M.value π s' := by
    intro a
    conv_lhs => rw [← M.evalOpQ_qValue π]
    simp only [evalOpQ, M.value_eq_avg_qValue π]
  conv_lhs => rw [M.value_eq_avg_qValue π]
  simp only [StationaryPolicy.avg, hQ]

/-- **L22.** A solution of the Bellman optimality equation is the optimal value `V*`. -/
theorem eq_optV_of_bellman {ν : S → ℝ}
    (hν : ∀ s, ν s = maxQ (fun s a => M.r s a + (M.γ : ℝ) * ∑ s', M.P s a s' * ν s') s) :
    ν = M.optV := by
  have hQ : M.optOp (fun s a => M.r s a + (M.γ : ℝ) * ∑ s', M.P s a s' * ν s') =
      fun s a => M.r s a + (M.γ : ℝ) * ∑ s', M.P s a s' * ν s' := by
    funext s a
    simp only [optOp, ← hν]
  funext s
  rw [hν s, M.eq_optQ_of_optOp_eq hQ]
  rfl

variable [DecidableEq S]

/-- **L23. The same value as goal 1.**

In words. For a stationary policy, the value defined through all histories (D13) is the value of
goal 1 (D6), the fixed point of the evaluation step. So everything proved in goal 1 applies.

Formula. `∑_t γ^t E^π[r(S_t, A_t)] = V^π(s₀)`, the unique solution of the Bellman equation.

Source. Slides 64 to 66, the value and the Bellman equation. -/
theorem histValue_stationary (π : StationaryPolicy S A) (s₀ : S) :
    M.toTimeVarying.histValue π.toMarkov.toHistory s₀ = M.value π s₀ :=
  M.toTimeVarying.histValue_eq_of_lookahead s₀ π.toMarkov (fun _ s => M.value π s)
    ‖M.value π‖ (fun _ s => (Real.norm_eq_abs _).symm.le.trans (norm_le_pi_norm (M.value π) s))
    (fun _ s => by
      simp only [StationaryPolicy.toMarkov_prob, toTimeVarying_r, toTimeVarying_P,
        toTimeVarying_γ]
      exact M.value_eq_sum π s)

/-- **L22. Step 2, upper half.** No Markov policy is better than `V*`. Slide 71. -/
theorem histValue_le_optV_of_markov (μ : MarkovPolicy S A) (s₀ : S) :
    M.toTimeVarying.histValue μ.toHistory s₀ ≤ M.optV s₀ :=
  M.toTimeVarying.histValue_le_of_lookahead μ.toHistory s₀ (fun _ s => M.optV s) ‖M.optV‖
    (fun _ s => (Real.norm_eq_abs _).symm.le.trans (norm_le_pi_norm M.optV s))
    (fun _ s a => by
      simp only [toTimeVarying_r, toTimeVarying_P, toTimeVarying_γ]
      rw [← M.optQ_eq s a]
      exact le_maxQ M.optQ s a)

/-- **T8. Theorem A, no policy beats `V*`.**

In words. No policy, not even one that remembers the whole past, has a larger value than `V*`.
The proof follows the slides. Step 1 turns the policy into a Markov policy with the same value,
and Step 2 shows that no Markov policy beats `V*`.

Formula. `V^π(s₀) ≤ V*(s₀)` for every policy `π` that remembers the past.

Source. Slide 68, Puterman Theorem 6.2.10, book Theorem 1.7. -/
theorem histValue_le_optV (π : HistoryPolicy S A) (s₀ : S) :
    M.toTimeVarying.histValue π s₀ ≤ M.optV s₀ := by
  rw [← M.toTimeVarying.histValue_markovOf π s₀]
  exact M.histValue_le_optV_of_markov _ s₀

/-- **T8. Step 3.** The greedy stationary policy of goal 1 attains `V*`. Slide 72. -/
theorem histValue_optPolicy [DecidableEq A] (s₀ : S) :
    M.toTimeVarying.histValue (StationaryPolicy.ofDet M.optPolicy).toMarkov.toHistory s₀ =
      M.optV s₀ := by
  rw [M.histValue_stationary, M.value_optPolicy]

/-- **L22. Step 2.** `V*` is the best value over Markov policies. Slide 71. -/
theorem optV_eq_iSup_markov (s₀ : S) :
    M.optV s₀ = ⨆ μ : MarkovPolicy S A, M.toTimeVarying.histValue μ.toHistory s₀ := by
  classical
  have hbdd : BddAbove
      (Set.range fun μ : MarkovPolicy S A => M.toTimeVarying.histValue μ.toHistory s₀) :=
    ⟨M.optV s₀, Set.forall_mem_range.mpr fun μ => M.histValue_le_optV_of_markov μ s₀⟩
  have : Nonempty (MarkovPolicy S A) := ⟨(StationaryPolicy.ofDet M.optPolicy).toMarkov⟩
  refine le_antisymm ?_ (ciSup_le fun μ => M.histValue_le_optV_of_markov μ s₀)
  rw [← M.histValue_optPolicy s₀]
  exact le_ciSup hbdd _

/-- **L22. Step 2, as on the slide.**

In words. Any function that solves the Bellman optimality equation is the best value that
Markov policies can reach.

Formula. If `ν(s) = max_a [r(s, a) + γ ∑_{s'} P(s' | s, a) ν(s')]` for all `s`, then
`ν(s₀) = sup_{π ∈ MR} V^π(s₀)`.

Source. Slide 71, Step 2. The slide inverts `I - γL` for the lower bound. We use the greedy
policy of goal 1 instead, a shorter route to the same statement. -/
theorem eq_iSup_markov_of_bellman {ν : S → ℝ}
    (hν : ∀ s, ν s = maxQ (fun s a => M.r s a + (M.γ : ℝ) * ∑ s', M.P s a s' * ν s') s)
    (s₀ : S) : ν s₀ = ⨆ μ : MarkovPolicy S A, M.toTimeVarying.histValue μ.toHistory s₀ := by
  rw [M.eq_optV_of_bellman hν]
  exact M.optV_eq_iSup_markov s₀

/-- **T8. Theorem A in the book's form.**

In words. The best value over all policies, including those that remember the past, is the
optimal value of goal 1, and a stationary deterministic policy reaches it.

Formula. `V*(s₀) = sup_π V^π(s₀)` over all policies `π`.

Source. Slide 68, Puterman Theorem 6.2.10, book Theorem 1.7, which defines `V*` this way. -/
theorem optV_eq_iSup_histValue (s₀ : S) :
    M.optV s₀ = ⨆ π : HistoryPolicy S A, M.toTimeVarying.histValue π s₀ := by
  classical
  have hbdd : BddAbove (Set.range fun π : HistoryPolicy S A => M.toTimeVarying.histValue π s₀) :=
    ⟨M.optV s₀, Set.forall_mem_range.mpr fun π => M.histValue_le_optV π s₀⟩
  have : Nonempty (HistoryPolicy S A) :=
    ⟨(StationaryPolicy.ofDet M.optPolicy).toMarkov.toHistory⟩
  refine le_antisymm ?_ (ciSup_le fun π => M.histValue_le_optV π s₀)
  rw [← M.histValue_optPolicy s₀]
  exact le_ciSup hbdd _

/-- **T8. Theorem A.** There is a stationary deterministic policy that is at least as good as
every policy, at every starting state. Slide 68. -/
theorem exists_optimal_stationary :
    ∃ π : StationaryPolicy S A, ∀ (s₀ : S) (σ : HistoryPolicy S A),
      M.toTimeVarying.histValue σ s₀ ≤ M.toTimeVarying.histValue π.toMarkov.toHistory s₀ := by
  classical
  exact ⟨StationaryPolicy.ofDet M.optPolicy, fun s₀ σ =>
    (M.histValue_le_optV σ s₀).trans (M.histValue_optPolicy s₀).ge⟩

end FiniteMDP

end TheoremA

/-! ## Part F. Theorem B, an optimal Markov policy exists in a changing world -/

section TheoremB

open scoped BoundedContinuousFunction

variable {S A : Type*} [Fintype S] [Fintype A] [Nonempty A]

omit [Fintype S] in
/-- The max over actions is at most the largest absolute value. -/
theorem abs_maxQ_le (Q : S → A → ℝ) (s : S) : |maxQ Q s| ≤ ‖Q s‖ := by
  have h := abs_maxQ_sub_maxQ_le Q 0 s
  have h0 : maxQ (0 : S → A → ℝ) s = 0 := by
    change (Finset.univ : Finset A).sup' Finset.univ_nonempty (fun _ => (0 : ℝ)) = 0
    exact Finset.sup'_const _ _
  rwa [h0, sub_zero, Pi.zero_apply, sub_zero] at h

/-- A deterministic Markov policy, which plays `d t s` in state `s` at time `t`. -/
def MarkovPolicy.ofDet [DecidableEq A] (d : ℕ → S → A) : MarkovPolicy S A where
  prob t := (StationaryPolicy.ofDet (d t)).prob
  nonneg t := (StationaryPolicy.ofDet (d t)).nonneg
  sum_eq_one t := (StationaryPolicy.ofDet (d t)).sum_eq_one

namespace TimeVaryingMDP

variable (M : TimeVaryingMDP S A)

/-- The Q-function at time `t` built from the values `V` at time `t + 1`,
`Q_t(s, a) = r_t(s, a) + γ ∑_{s'} P_t(s' | s, a) V_{t+1}(s')`. -/
def stepQ (V : ℕ → S → ℝ) (t : ℕ) : S → A → ℝ :=
  fun s a => M.r t s a + (M.γ : ℝ) * ∑ s', M.P t s a s' * V (t + 1) s'

/-- The optimality update keeps bounded sequences bounded. -/
theorem norm_maxQ_stepQ_le (f : ℕ →ᵇ (S → ℝ)) (t : ℕ) :
    ‖maxQ (M.stepQ f t)‖ ≤ |M.R| + (M.γ : ℝ) * ‖f‖ := by
  have hC : 0 ≤ |M.R| + (M.γ : ℝ) * ‖f‖ :=
    add_nonneg (abs_nonneg _) (mul_nonneg M.gamma_nonneg (norm_nonneg _))
  rw [pi_norm_le_iff_of_nonneg hC]
  intro s
  rw [Real.norm_eq_abs]
  refine (abs_maxQ_le _ s).trans ?_
  rw [pi_norm_le_iff_of_nonneg hC]
  intro a
  rw [Real.norm_eq_abs]
  have hsum : |∑ s', M.P t s a s' * f (t + 1) s'| ≤ ‖f‖ :=
    (abs_sum_mul_le_norm (M.P_nonneg t s a) (M.P_sum t s a) _).trans
      (f.norm_coe_le_norm (t + 1))
  have hr : |M.r t s a| ≤ |M.R| := (M.abs_r_le t s a).trans (le_abs_self _)
  have hg : |(M.γ : ℝ) * ∑ s', M.P t s a s' * f (t + 1) s'| ≤ (M.γ : ℝ) * ‖f‖ := by
    rw [abs_mul, abs_of_nonneg M.gamma_nonneg]
    exact mul_le_mul_of_nonneg_left hsum M.gamma_nonneg
  have h1 := abs_le.mp hr
  have h2 := abs_le.mp hg
  change |M.r t s a + (M.γ : ℝ) * ∑ s', M.P t s a s' * f (t + 1) s'| ≤ |M.R| + (M.γ : ℝ) * ‖f‖
  exact abs_le.mpr ⟨by linarith [h1.1, h2.1], by linarith [h1.2, h2.2]⟩

/-- The optimality update over time moves values by at most `γ` times the distance. -/
theorem dist_maxQ_stepQ_le (f g : ℕ →ᵇ (S → ℝ)) (t : ℕ) :
    dist (maxQ (M.stepQ f t)) (maxQ (M.stepQ g t)) ≤ (M.γ : ℝ) * dist f g := by
  have hd : 0 ≤ dist f g := dist_nonneg
  have hr : 0 ≤ (M.γ : ℝ) * dist f g := mul_nonneg M.gamma_nonneg hd
  have hnext : ‖f (t + 1) - g (t + 1)‖ ≤ dist f g := by
    rw [← dist_eq_norm]
    exact BoundedContinuousFunction.dist_coe_le_dist (t + 1)
  rw [dist_pi_le_iff hr]
  intro s
  rw [Real.dist_eq]
  refine (abs_maxQ_sub_maxQ_le _ _ s).trans ?_
  rw [pi_norm_le_iff_of_nonneg hr]
  intro a
  have key : M.stepQ f t s a - M.stepQ g t s a =
      (M.γ : ℝ) * ∑ s', M.P t s a s' * (f (t + 1) - g (t + 1)) s' := by
    simp only [stepQ, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]
    ring
  rw [Pi.sub_apply, Real.norm_eq_abs, key, abs_mul, abs_of_nonneg M.gamma_nonneg]
  exact mul_le_mul_of_nonneg_left
    ((abs_sum_mul_le_norm (M.P_nonneg t s a) (M.P_sum t s a) _).trans hnext) M.gamma_nonneg

/-- The optimality update over time, on bounded sequences of value functions,
`(T ν)_t(s) = max_a [r_t(s, a) + γ ∑_{s'} P_t(s' | s, a) ν_{t+1}(s')]`. -/
def optOpTime (f : ℕ →ᵇ (S → ℝ)) : ℕ →ᵇ (S → ℝ) :=
  BoundedContinuousFunction.ofNormedAddCommGroupDiscrete (fun t => maxQ (M.stepQ f t))
    (|M.R| + (M.γ : ℝ) * ‖f‖) (M.norm_maxQ_stepQ_le f)

/-- **L24. The update over time contracts.**

In words. On bounded sequences of value functions, one step of the optimality update over
time brings any two sequences closer, by the factor `γ`.

Formula. `‖T ν - T ν'‖ ≤ γ ‖ν - ν'‖` in the sup norm over `t` and `s`.

Source. The same idea as goal 1's L5 and slide 72, now with time in the state. -/
theorem contractingWith_optOpTime : ContractingWith M.γ M.optOpTime := by
  refine ⟨M.γ_lt_one, LipschitzWith.of_dist_le_mul fun f g => ?_⟩
  rw [BoundedContinuousFunction.dist_le (mul_nonneg M.gamma_nonneg dist_nonneg)]
  intro t
  exact M.dist_maxQ_stepQ_le f g t

/-- **D14. The optimal values over time.**

In words. The values of a world that changes over time, one function for each time, defined as
the unique bounded solution of the Bellman optimality equation over time.

Formula. `V*_t(s) = max_a [r_t(s, a) + γ ∑_{s'} P_t(s' | s, a) V*_{t+1}(s')]` for all `t` and `s`.

Source. The time-dependent optimality equations behind slide 73. Not in the book. -/
def optValue : ℕ →ᵇ (S → ℝ) := ContractingWith.fixedPoint M.optOpTime M.contractingWith_optOpTime

theorem optOpTime_optValue : M.optOpTime M.optValue = M.optValue :=
  M.contractingWith_optOpTime.fixedPoint_isFixedPt

/-- **D14.** The Bellman optimality equation over time. -/
theorem optValue_eq (t : ℕ) (s : S) : M.optValue t s = maxQ (M.stepQ M.optValue t) s := by
  conv_lhs => rw [← M.optOpTime_optValue]
  rfl

theorem abs_optValue_le (t : ℕ) (s : S) : |M.optValue t s| ≤ ‖M.optValue‖ :=
  (Real.norm_eq_abs _).symm.le.trans
    ((norm_le_pi_norm (M.optValue t) s).trans (M.optValue.norm_coe_le_norm t))

/-- The greedy Markov policy of the optimal values over time. -/
def greedyMarkov [DecidableEq A] : MarkovPolicy S A :=
  MarkovPolicy.ofDet fun t => greedy (M.stepQ M.optValue t)

theorem greedyMarkov_prob [DecidableEq A] (t : ℕ) (s : S) (a : A) :
    M.greedyMarkov.prob t s a = if a = greedy (M.stepQ M.optValue t) s then 1 else 0 := rfl

variable [DecidableEq S]

/-- **T9. Theorem B, upper half.** No policy, not even one that remembers the past, beats the
optimal values over time. Slide 73. -/
theorem histValue_le_optValue (π : HistoryPolicy S A) (s₀ : S) :
    M.histValue π s₀ ≤ M.optValue 0 s₀ :=
  M.histValue_le_of_lookahead π s₀ M.optValue ‖M.optValue‖ M.abs_optValue_le
    (fun t s a => by
      rw [M.optValue_eq t s]
      exact le_maxQ (M.stepQ M.optValue t) s a)

/-- **T9. Theorem B, lower half.** The greedy Markov policy attains the optimal values. -/
theorem histValue_greedyMarkov [DecidableEq A] (s₀ : S) :
    M.histValue M.greedyMarkov.toHistory s₀ = M.optValue 0 s₀ :=
  M.histValue_eq_of_lookahead s₀ M.greedyMarkov M.optValue ‖M.optValue‖ M.abs_optValue_le
    (fun t s => by
      rw [M.optValue_eq t s, maxQ_eq_greedy]
      simp only [M.greedyMarkov_prob, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq',
        Finset.mem_univ, ite_true, stepQ])

/-- **T9. Theorem B, an optimal Markov policy exists in a world that changes over time.**

In words. When the transitions and rewards change over time, there is a deterministic Markov
policy, one that looks only at the time and the current state, that is at least as good as
every policy, including those that remember the whole past.

Formula. There is a Markov `μ*` with `V^π(s₀) ≤ V^{μ*}(s₀)` for all `s₀` and all `π`.

Source. Slide 73 and Puterman Theorem 5.5.1, as cited there. Not in the book, whose nearest
result is the finite-horizon Theorem 1.9. -/
theorem exists_optimal_markov :
    ∃ μ : MarkovPolicy S A, ∀ (s₀ : S) (π : HistoryPolicy S A),
      M.histValue π s₀ ≤ M.histValue μ.toHistory s₀ := by
  classical
  exact ⟨M.greedyMarkov, fun s₀ π =>
    (M.histValue_le_optValue π s₀).trans (M.histValue_greedyMarkov s₀).ge⟩

end TimeVaryingMDP

namespace FiniteMDP

variable (M : FiniteMDP S A)

/-- **L25. Without time changes, nothing depends on time.**

In words. If the world is the same at every time, its optimal values over time are the optimal
values `V*` of goal 1 at every time.

Formula. `V*_t = V*` for every `t`.

Source. Slide 68, “when the system dynamics satisfies the Markov and time-homogeneity
assumption, so does the optimal policy”, and the pictures on slides 74 and 75. -/
theorem optValue_toTimeVarying (t : ℕ) : M.toTimeVarying.optValue t = M.optV := by
  have hfix : M.toTimeVarying.optOpTime (BoundedContinuousFunction.const ℕ M.optV) =
      BoundedContinuousFunction.const ℕ M.optV := by
    ext t' s
    have hQ : M.toTimeVarying.stepQ (BoundedContinuousFunction.const ℕ M.optV) t' = M.optQ := by
      funext s a
      rw [M.optQ_eq s a]
      rfl
    change maxQ (M.toTimeVarying.stepQ (BoundedContinuousFunction.const ℕ M.optV) t') s = M.optV s
    rw [hQ]
    rfl
  have h := M.toTimeVarying.contractingWith_optOpTime.fixedPoint_unique hfix
  exact congrArg (fun f : ℕ →ᵇ (S → ℝ) => f t) h.symm

/-- **L25.** Without time changes, the Q-functions over time are the `Q*` of goal 1. -/
theorem stepQ_optValue (t : ℕ) :
    M.toTimeVarying.stepQ M.toTimeVarying.optValue t = M.optQ := by
  funext s a
  rw [M.optQ_eq s a]
  simp only [TimeVaryingMDP.stepQ, M.optValue_toTimeVarying, toTimeVarying_r, toTimeVarying_P,
    toTimeVarying_γ]

/-- **L25.** Without time changes, the optimal Markov policy of Theorem B is the stationary
policy of Theorem A. -/
theorem greedyMarkov_toTimeVarying [DecidableEq A] (t : ℕ) (s : S) (a : A) :
    M.toTimeVarying.greedyMarkov.prob t s a = (StationaryPolicy.ofDet M.optPolicy).prob s a := by
  rw [TimeVaryingMDP.greedyMarkov_prob, M.stepQ_optValue t]
  rfl

end FiniteMDP

end TheoremB

end Learning
