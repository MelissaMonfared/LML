/-
Copyright (c) 2026. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Melissa Monfared
-/
import LeanMachineLearning.ReinforcementLearning.MDP.Discounted.RandomRuns

/-!
# Frame stacking

Slides 54 to 56 of Chengchun Shi's Lecture 1. When the next state depends on the last few steps
and not only on the current state, the process is not an MDP. Concatenating the last `k` states
and actions with the current state gives a new state, and on these stacked states the process
is an MDP again. Atari games stack the 4 most recent frames [Mnih et al., 2015], and in the
diabetes study of Shi et al. (2020) the Markov property holds with the 4 most recent
observations.

This file defines decision processes of order `k` (D19) and their stacked MDP (D20), shows that
the window of a stacked state moves forward deterministically (L31), and proves with Theorem A
of goal 0 that some policy which looks only at the last `k` steps and the current state is
optimal among all policies of the stacked process, also over random runs (T12).

Labels such as D19 refer to the blueprint. The main statement of every piece has a comment in
three parts, in words, as a formula, and its source.
-/

set_option linter.unusedSectionVars false

open scoped NNReal

noncomputable section

namespace Learning

/-- **D19. A decision process of order `k`.**

In words. A world in which the next state and the reward may depend on the last `k` states and
actions, not only on the current state and action.

Formula. `P(s' | w, s, a) ≥ 0` with `∑_{s'} P(s' | w, s, a) = 1`, rewards `r(w, s, a)` and a
discount `0 ≤ γ < 1`, where `w` is the window of the last `k` pairs.

Source. Slide 54 of Lecture 1, converting non-MDPs into MDPs. -/
structure OrderMDP (S A : Type*) [Fintype S] (k : ℕ) where
  /-- `P w s a s'` is the probability of moving to `s'` after playing `a` in `s`, when the last
  `k` pairs were `w`. -/
  P : (Fin k → S × A) → S → A → S → ℝ
  P_nonneg : ∀ w s a s', 0 ≤ P w s a s'
  P_sum : ∀ w s a, ∑ s', P w s a s' = 1
  /-- `r w s a` is the reward for playing `a` in `s`, when the last `k` pairs were `w`. -/
  r : (Fin k → S × A) → S → A → ℝ
  /-- The discount factor. -/
  γ : ℝ≥0
  γ_lt_one : γ < 1

variable {S A : Type*} [Fintype S] [Fintype A] [DecidableEq S] [DecidableEq A] {k : ℕ}

/-- The window after one more step. The oldest pair leaves and the newest pair enters. -/
def shiftWindow (w : Fin k → S × A) (p : S × A) : Fin k → S × A :=
  fun i => if h : (i : ℕ) + 1 < k then w ⟨(i : ℕ) + 1, h⟩ else p

namespace OrderMDP

variable (M : OrderMDP S A k)

/-- **D20. Frame stacking.**

In words. The stacked state is the window of the last `k` states and actions together with the
current state. After a step, the window moves forward by the pair just played, and the new
state is drawn as in the original world.

Formula. `P_stack((w', s') | (w, s), a) = P(s' | w, s, a)` when `w'` is `w` shifted by `(s, a)`,
and `0` otherwise. The reward is `r(w, s, a)`.

Source. Slide 54, concatenating measurements over multiple time steps. Slides 55 and 56, the
Atari and diabetes examples with `k = 4`. -/
def stack : FiniteMDP ((Fin k → S × A) × S) A where
  P x a y := if y.1 = shiftWindow x.1 (x.2, a) then M.P x.1 x.2 a y.2 else 0
  P_nonneg x a y := by
    show 0 ≤ if y.1 = shiftWindow x.1 (x.2, a) then M.P x.1 x.2 a y.2 else 0
    split_ifs
    · exact M.P_nonneg _ _ _ _
    · exact le_refl 0
  P_sum x a := by
    show ∑ y : (Fin k → S × A) × S,
      (if y.1 = shiftWindow x.1 (x.2, a) then M.P x.1 x.2 a y.2 else 0) = 1
    rw [Fintype.sum_prod_type, Finset.sum_eq_single (shiftWindow x.1 (x.2, a))]
    · simpa using M.P_sum x.1 x.2 a
    · intro w _ hw
      simp [hw]
    · intro h
      exact absurd (Finset.mem_univ _) h
  r x a := M.r x.1 x.2 a
  γ := M.γ
  γ_lt_one := M.γ_lt_one

theorem stack_P (x : (Fin k → S × A) × S) (a : A) (y : (Fin k → S × A) × S) :
    M.stack.P x a y = if y.1 = shiftWindow x.1 (x.2, a) then M.P x.1 x.2 a y.2 else 0 :=
  rfl

/-- **L31. The window moves forward deterministically.**

In words. In the stacked world, the next window is always the old window shifted by the pair
just played. Every other next window has probability zero, so the next stacked state depends
only on the current stacked state and the action, which is the Markov property.

Formula. `P_stack((w', s') | (w, s), a) = 0` unless `w'` is `w` shifted by `(s, a)`.

Source. Slide 54. -/
theorem stack_P_eq_zero (x : (Fin k → S × A) × S) (a : A) (y : (Fin k → S × A) × S)
    (hy : y.1 ≠ shiftWindow x.1 (x.2, a)) : M.stack.P x a y = 0 := by
  simp [stack_P, hy]

/-- **T12. Frame stacking.**

In words. Some policy that looks only at the last `k` states and actions and at the current
state is optimal among all policies of the stacked process, including those that remember the
whole past.

Formula. There is a stationary `π` on stacked states with `V^σ(x₀) ≤ V^π(x₀)` for every start
`x₀` and every policy `σ` that remembers the past.

Source. Slides 54 to 56, with Theorem A of goal 0 (slide 68) applied to the stacked MDP. -/
theorem exists_optimal_window_policy [Nonempty A] :
    ∃ π : StationaryPolicy ((Fin k → S × A) × S) A, ∀ (x₀ : (Fin k → S × A) × S)
      (σ : HistoryPolicy ((Fin k → S × A) × S) A),
      M.stack.toTimeVarying.histValue σ x₀ ≤
        M.stack.toTimeVarying.histValue π.toMarkov.toHistory x₀ :=
  M.stack.exists_optimal_stationary

/-- **T12** over random runs. The same window policy is optimal when values are averages over
LML's random runs, the definition of slide 64. -/
theorem exists_optimal_window_policy_runs [Nonempty A] [MeasurableSpace S]
    [MeasurableSingletonClass S] [MeasurableSpace A] [MeasurableSingletonClass A] :
    ∃ π : StationaryPolicy ((Fin k → S × A) × S) A, ∀ (x₀ : (Fin k → S × A) × S)
      (σ : HistoryPolicy ((Fin k → S × A) × S) A),
      M.stack.toTimeVarying.runValue σ x₀ ≤
        M.stack.toTimeVarying.runValue π.toMarkov.toHistory x₀ :=
  M.stack.exists_optimal_stationary_runs

end OrderMDP

end Learning
