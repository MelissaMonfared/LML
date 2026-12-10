/-
Copyright (c) 2026. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Melissa Monfared
-/
import LeanMachineLearning.ReinforcementLearning.MDP.Discounted.OptimalPolicy
import LeanMachineLearning.SequentialLearning.IonescuTulceaSpace
import LeanMachineLearning.SequentialLearning.Deterministic

/-!
# Values over random runs

Goal 4 of the RL plan. Slide 64 of Chengchun Shi's Lecture 1 defines the value of a policy as
an average over random runs. Goal 0 computes the same value step by step from probabilities
(D13 in `OptimalPolicy.lean`). This file proves that the two agree, with the random runs that
LML builds for its bandits, the trajectory measure `trajMeasure` of
`SequentialLearning/IonescuTulceaSpace.lean`.

Step 1 puts our worlds and policies inside LML. A world that changes over time becomes an LML
environment whose observations are states and whose feedbacks are rewards (D15), and a policy
that remembers the past becomes an LML algorithm (D16). The environment is one of LML's
deterministic environments, `detEnvironment`, since its rewards are not random.

Step 2 defines the value over random runs (D17), the average over LML's trajectory measure of
the discounted sum of rewards, and proves that along almost every run the reward of each round
is the reward of its state and action (L26), with LML's `IsDeterministicEnv.feedback_ae_eq`.

Step 3 proves L27, that the probability over random runs of a history of states and actions,
together with the current state, is goal 0's history probability `histProb` (D12). The proof
is an induction over time. One step of a run multiplies the probability by the chance of the
action and the chance of the next state, which is the recursion of `histProb`. Each factor comes
from one general fact, `measure_inter_eq_mul_of_hasCondDistrib`, about probabilities under a
conditional law, applied to LML's `IT.hasCondDistrib_obs` and `IT.hasCondDistrib_action`.

Step 4 proves L28, that the average reward at each time over random runs is goal 0's expected
reward `expReward`, by adding L27 over all pasts, and L29, that the average of the discounted
sum of rewards is the discounted sum of the averages. The rewards are bounded, so Mathlib's
`integral_tsum_of_summable_integral_norm` swaps the integral and the series.

Step 5 proves T10, that the value over random runs is goal 0's value, and T11, Theorems A and B
of goal 0 for the value of slide 64. In an MDP no policy beats the optimal stationary policy,
and in a world that changes over time no policy beats the optimal Markov policy, when values
are averages over random runs.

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

theorem measurable_histPairs {S A : Type*} [MeasurableSpace S] [MeasurableSpace A] (n : ℕ) :
    Measurable fun h : Hist S A ℝ n => histPairs h := by
  change Measurable fun h : Hist S A ℝ n => fun i : Fin n => ((h i).obs, (h i).action)
  fun_prop

/-- The first `k + 1` pairs of a run are `past` when the first `k` pairs are the first part of
`past`, and the state and the action at time `k` are its last pair. -/
theorem setOf_histPairs_succ {S A : Type*} (k : ℕ) (past : Fin (k + 1) → S × A) :
    {ω : ℕ → Round S A ℝ | histPairs (IT.hist (k + 1) ω) = past} =
      {ω | histPairs (IT.hist k ω) = Fin.init past ∧ IT.obs k ω = (past (Fin.last k)).1} ∩
        {ω | IT.action k ω = (past (Fin.last k)).2} := by
  ext ω
  simp only [Set.mem_ofPred_eq, Set.mem_inter_iff]
  constructor
  · rintro rfl
    exact ⟨⟨rfl, rfl⟩, rfl⟩
  · rintro ⟨⟨h1, h2⟩, h3⟩
    funext i
    induction i using Fin.lastCases with
    | last => exact Prod.ext h2 h3
    | cast j => exact congrFun h1 j

/-- A probability under a conditional law. If `Y` has the conditional law `κ` given `X`, and
`κ` gives the set `C` the same mass `c` at every point of `B`, then the probability that
`X ∈ B` and `Y ∈ C` is the probability that `X ∈ B`, times `c`. -/
theorem measure_inter_eq_mul_of_hasCondDistrib {Ω α β : Type*} {mΩ : MeasurableSpace Ω}
    {mα : MeasurableSpace α} {mβ : MeasurableSpace β} {P : Measure Ω} [IsFiniteMeasure P]
    {X : Ω → α} {Y : Ω → β} {κ : Kernel α β} [IsSFiniteKernel κ]
    (h : HasCondDistrib Y X κ P) (hX : Measurable X) (hY : Measurable Y) {B : Set α}
    {C : Set β} (hB : MeasurableSet B) (hC : MeasurableSet C) {c : ℝ≥0∞}
    (hc : ∀ x ∈ B, κ x C = c) :
    P (X ⁻¹' B ∩ Y ⁻¹' C) = P (X ⁻¹' B) * c := by
  have h1 : P (X ⁻¹' B ∩ Y ⁻¹' C) = P.map (fun ω => (X ω, Y ω)) (B ×ˢ C) := by
    rw [Measure.map_apply (hX.prodMk hY) (hB.prod hC), Set.mk_preimage_prod]
  rw [h1, h.map_eq, Measure.compProd_apply_prod hB hC, setLIntegral_congr_fun hB hc,
    setLIntegral_const, Measure.map_apply hX hB, mul_comm]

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

theorem transKernel_apply_singleton (k : ℕ) (s : S) (a : A) (s' : S) :
    M.transKernel k (s, a) {s'} = ENNReal.ofReal (M.P k s a s') := by
  rw [transKernel, Kernel.coe_mk, PMF.toMeasure_apply_singleton _ _ (measurableSet_singleton s')]
  rfl

/-- The observation kernels of the environment. At time `0` the state is `s₀`, and at time
`k + 1` it is drawn from `P_k` given the state and the action of the last round. -/
def obsKernel (s₀ : S) : (n : ℕ) → Kernel (Hist S A ℝ n) S
  | 0 => Kernel.const _ (Measure.dirac s₀)
  | k + 1 => (M.transKernel k).comap
      (fun h : Hist S A ℝ (k + 1) => ((h (Fin.last k)).obs, (h (Fin.last k)).action))
      (by fun_prop)

instance (s₀ : S) (n : ℕ) : IsMarkovKernel (M.obsKernel s₀ n) := by
  cases n <;> simp only [obsKernel] <;> infer_instance

theorem obsKernel_succ_apply (s₀ : S) (k : ℕ) (h : Hist S A ℝ (k + 1)) (s' : S) :
    M.obsKernel s₀ (k + 1) h {s'} =
      ENNReal.ofReal (M.P k (histPairs h (Fin.last k)).1 (histPairs h (Fin.last k)).2 s') := by
  rw [obsKernel, Kernel.comap_apply]
  exact M.transKernel_apply_singleton k _ _ s'

/-- The reward function of the environment at time `n`. The feedback of a round is the reward
of its state and action. -/
def rewardFun (n : ℕ) : (Hist S A ℝ n × S) × A → ℝ := fun x => M.r n x.1.2 x.2

omit [Fintype A] in
theorem measurable_rewardFun [Finite A] (n : ℕ) : Measurable (M.rewardFun n) :=
  Measurable.comp (g := fun sa : S × A => M.r n sa.1 sa.2)
    (f := fun x : (Hist S A ℝ n × S) × A => (x.1.2, x.2)) Measurable.of_discrete (by fun_prop)

/-- **D15. Our world as an LML environment.**

In words. The first state is always `s₀`. After that, the next state is drawn from `P_n` given
the state and the action of the last round, and the feedback of every round is its reward.

Formula. `O_0 = s₀`, `O_{n+1} ~ P_n(· | O_n, A_n)` and `Y_n = r_n(O_n, A_n)`.

Source. Slides 37 and 38 of Lecture 1, the agent and the environment. The environment is
built with LML's `detEnvironment`, like LML's other environments whose feedback is not random. -/
def toEnvironment (s₀ : S) : Environment S A ℝ :=
  detEnvironment (M.obsKernel s₀) M.rewardFun M.measurable_rewardFun

instance (s₀ : S) : IsDeterministicEnv (M.toEnvironment s₀) := by
  unfold toEnvironment
  infer_instance

theorem toEnvironment_obs (s₀ : S) (n : ℕ) : (M.toEnvironment s₀).obs n = M.obsKernel s₀ n :=
  rfl

theorem feedbackFun_toEnvironment (s₀ : S) (n : ℕ) :
    feedbackFun (M.toEnvironment s₀) n = M.rewardFun n :=
  feedbackFun_detEnvironment n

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

theorem actionKernel_apply_singleton (n : ℕ) (past : Fin n → S × A) (s : S) (a : A) :
    π.actionKernel n (past, s) {a} = ENNReal.ofReal (π.prob n past s a) := by
  rw [actionKernel, Kernel.coe_mk, PMF.toMeasure_apply_singleton _ _ (measurableSet_singleton a)]
  rfl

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

instance (n : ℕ) : IsMarkovKernel (π.toAlgorithm.policy n) :=
  π.toAlgorithm.isMarkovKernel_policy n

end HistoryPolicy

/-! ### The value over random runs -/

namespace TimeVaryingMDP

variable (M : TimeVaryingMDP S A)

/-- **D17. The value over random runs.**

In words. Play the policy in the world again and again from `s₀`, add up the discounted rewards
of each run, and take the average over all runs.

Formula. `V^π_runs(s₀) = E[∑_t γ^t R_t]`, the expectation under LML's trajectory measure.

Source. Slide 64 of Lecture 1, `V^π(s) = E^π[∑_i γ^i R_{i+t} | S_t = s]`. Book Section 1.1. -/
def runValue (π : HistoryPolicy S A) (s₀ : S) : ℝ :=
  ∫ ω, ∑' t, (M.γ : ℝ) ^ t * IT.feedback t ω ∂(trajMeasure π.toAlgorithm (M.toEnvironment s₀))

/-- **L26. Rewards are what the world pays.**

In words. Along almost every random run, the reward of each round is the reward of its state
and its action.

Formula. `R_t = r_t(S_t, A_t)` almost surely, for every time `t`.

Source. Our own step, from LML's `IsDeterministicEnv.feedback_ae_eq`. -/
theorem feedback_ae_eq (π : HistoryPolicy S A) (s₀ : S) (t : ℕ) :
    ∀ᵐ ω ∂(trajMeasure π.toAlgorithm (M.toEnvironment s₀)),
      IT.feedback t ω = M.r t (IT.obs t ω) (IT.action t ω) := by
  filter_upwards [IsDeterministicEnv.feedback_ae_eq
    (IT.isAlgEnvSeq_trajMeasure π.toAlgorithm (M.toEnvironment s₀)) t] with ω hω
  exact hω.trans (congrFun (M.feedbackFun_toEnvironment s₀ t) _)

/-- **L26.** Along almost every random run, every reward is bounded by `R`. -/
theorem abs_feedback_le (π : HistoryPolicy S A) (s₀ : S) (t : ℕ) :
    ∀ᵐ ω ∂(trajMeasure π.toAlgorithm (M.toEnvironment s₀)), |IT.feedback t ω| ≤ M.R := by
  filter_upwards [M.feedback_ae_eq π s₀ t] with ω hω
  rw [hω]
  exact M.abs_r_le t _ _

/-! ### The law of the past and the current state -/

/-- One step of a run, the state. Given the earlier pairs `past`, the state at time `n` has the
probability `c` that the observation kernel gives it after `past`. -/
theorem measure_hist_obs_eq_mul (π : HistoryPolicy S A) (s₀ : S) (n : ℕ)
    (past : Fin n → S × A) (s : S) {c : ℝ≥0∞}
    (hc : ∀ h : Hist S A ℝ n, histPairs h = past → M.obsKernel s₀ n h {s} = c) :
    trajMeasure π.toAlgorithm (M.toEnvironment s₀)
        {ω | histPairs (IT.hist n ω) = past ∧ IT.obs n ω = s} =
      trajMeasure π.toAlgorithm (M.toEnvironment s₀) {ω | histPairs (IT.hist n ω) = past} *
        c := by
  have h := IT.hasCondDistrib_obs π.toAlgorithm (M.toEnvironment s₀) n
  rw [toEnvironment_obs] at h
  exact measure_inter_eq_mul_of_hasCondDistrib h (IT.measurable_hist n) (IT.measurable_obs n)
    (measurable_histPairs n (measurableSet_singleton past)) (measurableSet_singleton s) hc

/-- One step of a run, the action. Given the earlier pairs `past` and the current state `s`,
the action `a` has the probability `π_k(a | past, s)`. -/
theorem measure_hist_obs_action (π : HistoryPolicy S A) (s₀ : S) (k : ℕ)
    (past : Fin k → S × A) (s : S) (a : A) :
    trajMeasure π.toAlgorithm (M.toEnvironment s₀)
        ({ω | histPairs (IT.hist k ω) = past ∧ IT.obs k ω = s} ∩ {ω | IT.action k ω = a}) =
      trajMeasure π.toAlgorithm (M.toEnvironment s₀)
          {ω | histPairs (IT.hist k ω) = past ∧ IT.obs k ω = s} *
        ENNReal.ofReal (π.prob k past s a) := by
  have hB : MeasurableSet {x : Hist S A ℝ k × S | histPairs x.1 = past ∧ x.2 = s} :=
    ((measurable_histPairs k).comp measurable_fst (measurableSet_singleton past)).inter
      (measurable_snd (measurableSet_singleton s))
  refine measure_inter_eq_mul_of_hasCondDistrib
    (IT.hasCondDistrib_action π.toAlgorithm (M.toEnvironment s₀) k)
    ((IT.measurable_hist k).prodMk (IT.measurable_obs k)) (IT.measurable_action k) hB
    (measurableSet_singleton a) fun x hx => ?_
  obtain ⟨h1, h2⟩ := hx
  change π.actionKernel k (histPairs x.1, x.2) {a} = _
  rw [h1, h2, π.actionKernel_apply_singleton]

variable [DecidableEq S]

theorem histProb_zero (π : HistoryPolicy S A) (s₀ : S) (past : Fin 0 → S × A) (s : S) :
    M.histProb π s₀ 0 past s = if s = s₀ then 1 else 0 :=
  rfl

theorem histProb_succ (π : HistoryPolicy S A) (s₀ : S) (k : ℕ) (past : Fin (k + 1) → S × A)
    (s : S) :
    M.histProb π s₀ (k + 1) past s =
      M.histProb π s₀ k (Fin.init past) (past (Fin.last k)).1 *
        π.prob k (Fin.init past) (past (Fin.last k)).1 (past (Fin.last k)).2 *
        M.P k (past (Fin.last k)).1 (past (Fin.last k)).2 s :=
  rfl

theorem obsKernel_zero_apply (s₀ : S) (h : Hist S A ℝ 0) (s : S) :
    M.obsKernel s₀ 0 h {s} = ENNReal.ofReal (if s = s₀ then 1 else 0) := by
  rw [obsKernel, Kernel.const_apply, Measure.dirac_apply]
  by_cases hs : s = s₀
  · subst hs
    simp
  · simp [hs, Ne.symm hs]

/-- **L27. The law of the past and the current state.**

In words. The probability that a random run has made exactly the states and actions `past` by
time `t` and is in state `s` at time `t` is the probability of that history in goal 0.

Formula. `Pr_runs((S_0, A_0), …, (S_{t-1}, A_{t-1}) = past, S_t = s) = Pr^π_{s₀}(past, s)`.

Source. Slide 70, equation (1), where the probability of a history is the product of the
chances of the actions and of the next states. Our own proof, by induction over time, from
LML's conditional laws `IT.hasCondDistrib_obs` and `IT.hasCondDistrib_action`. -/
theorem measure_hist_eq (π : HistoryPolicy S A) (s₀ : S) (t : ℕ) (past : Fin t → S × A)
    (s : S) :
    trajMeasure π.toAlgorithm (M.toEnvironment s₀)
        {ω | histPairs (IT.hist t ω) = past ∧ IT.obs t ω = s} =
      ENNReal.ofReal (M.histProb π s₀ t past s) := by
  induction t generalizing s with
  | zero =>
    rw [M.measure_hist_obs_eq_mul π s₀ 0 past s (c := ENNReal.ofReal (if s = s₀ then 1 else 0))
      fun h _ => M.obsKernel_zero_apply s₀ h s]
    have huniv : {ω : ℕ → Round S A ℝ | histPairs (IT.hist 0 ω) = past} = Set.univ :=
      Set.eq_univ_of_forall fun ω =>
        show histPairs (IT.hist 0 ω) = past from Subsingleton.elim _ _
    rw [huniv, measure_univ, one_mul, histProb_zero]
  | succ k ih =>
    rw [M.measure_hist_obs_eq_mul π s₀ (k + 1) past s
        (c := ENNReal.ofReal (M.P k (past (Fin.last k)).1 (past (Fin.last k)).2 s))
        fun h hh => by rw [M.obsKernel_succ_apply, hh],
      setOf_histPairs_succ, M.measure_hist_obs_action, ih, histProb_succ,
      ENNReal.ofReal_mul (mul_nonneg (M.histProb_nonneg π s₀ k _ _) (π.nonneg k _ _ _)),
      ENNReal.ofReal_mul (M.histProb_nonneg π s₀ k _ _)]

/-! ### The expected reward at each time -/

/-- The probability that a random run is in state `s` at time `t` and plays `a` is goal 0's
state-action marginal, the sum of L27 over all pasts. -/
theorem measure_obs_action_eq (π : HistoryPolicy S A) (s₀ : S) (t : ℕ) (s : S) (a : A) :
    trajMeasure π.toAlgorithm (M.toEnvironment s₀) {ω | IT.obs t ω = s ∧ IT.action t ω = a} =
      ENNReal.ofReal (M.occ π s₀ t s a) := by
  have hU : {ω : ℕ → Round S A ℝ | IT.obs t ω = s ∧ IT.action t ω = a} =
      ⋃ past : Fin t → S × A,
        ({ω | histPairs (IT.hist t ω) = past ∧ IT.obs t ω = s} ∩ {ω | IT.action t ω = a}) := by
    ext ω
    simp only [Set.mem_ofPred_eq, Set.mem_iUnion, Set.mem_inter_iff]
    constructor
    · rintro ⟨h1, h2⟩
      exact ⟨histPairs (IT.hist t ω), ⟨rfl, h1⟩, h2⟩
    · rintro ⟨_, ⟨_, h1⟩, h2⟩
      exact ⟨h1, h2⟩
  have hmeas : ∀ past : Fin t → S × A, MeasurableSet
      ({ω : ℕ → Round S A ℝ | histPairs (IT.hist t ω) = past ∧ IT.obs t ω = s} ∩
        {ω | IT.action t ω = a}) := fun past =>
    ((((measurable_histPairs t).comp (IT.measurable_hist t)) (measurableSet_singleton past)).inter
      ((IT.measurable_obs t) (measurableSet_singleton s))).inter
      ((IT.measurable_action t) (measurableSet_singleton a))
  have hdisj : Pairwise (Function.onFun Disjoint fun past : Fin t → S × A =>
      ({ω : ℕ → Round S A ℝ | histPairs (IT.hist t ω) = past ∧ IT.obs t ω = s} ∩
        {ω | IT.action t ω = a})) := by
    intro p q hpq
    show Disjoint _ _
    exact Set.disjoint_left.mpr fun ω hp hq => hpq (hp.1.1.symm.trans hq.1.1)
  rw [hU, measure_iUnion hdisj hmeas, tsum_fintype]
  simp only [M.measure_hist_obs_action, M.measure_hist_eq]
  rw [occ, ENNReal.ofReal_sum_of_nonneg fun past _ =>
    mul_nonneg (M.histProb_nonneg π s₀ t past s) (π.nonneg t past s a)]
  refine Finset.sum_congr rfl fun past _ => ?_
  rw [ENNReal.ofReal_mul (M.histProb_nonneg π s₀ t past s)]

/-- **L28. The expected reward at each time.**

In words. Averaged over random runs, the reward at time `t` is goal 0's expected reward at time
`t`, the reward of each state and action weighted by the chance of being there.

Formula. `E_runs[R_t] = ∑_{s,a} p^π_t(s, a) r_t(s, a)`.

Source. Our own step. The book and the slides use it without proof when they pass from the
expectation to sums over states and actions. -/
theorem integral_feedback_eq (π : HistoryPolicy S A) (s₀ : S) (t : ℕ) :
    ∫ ω, IT.feedback t ω ∂(trajMeasure π.toAlgorithm (M.toEnvironment s₀)) =
      M.expReward π s₀ t := by
  have hZ : Measurable fun ω : ℕ → Round S A ℝ => (IT.obs t ω, IT.action t ω) :=
    (IT.measurable_obs t).prodMk (IT.measurable_action t)
  have h1 : ∫ ω, IT.feedback t ω ∂(trajMeasure π.toAlgorithm (M.toEnvironment s₀)) =
      ∫ z, M.r t z.1 z.2 ∂((trajMeasure π.toAlgorithm (M.toEnvironment s₀)).map
        fun ω => (IT.obs t ω, IT.action t ω)) := by
    rw [integral_map hZ.aemeasurable
      (Measurable.of_discrete (f := fun z : S × A => M.r t z.1 z.2)).aestronglyMeasurable]
    exact integral_congr_ae (M.feedback_ae_eq π s₀ t)
  have h2 : ∫ z, M.r t z.1 z.2 ∂((trajMeasure π.toAlgorithm (M.toEnvironment s₀)).map
        fun ω => (IT.obs t ω, IT.action t ω)) =
      ∑ z : S × A, ((trajMeasure π.toAlgorithm (M.toEnvironment s₀)).map
        fun ω => (IT.obs t ω, IT.action t ω)).real {z} • M.r t z.1 z.2 :=
    integral_fintype Integrable.of_finite
  rw [h1, h2, Fintype.sum_prod_type, expReward]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ => ?_
  rw [smul_eq_mul, measureReal_def, Measure.map_apply hZ (measurableSet_singleton _),
    ← Set.singleton_prod_singleton]
  change (trajMeasure π.toAlgorithm (M.toEnvironment s₀)
    {ω | IT.obs t ω = s ∧ IT.action t ω = a}).toReal * M.r t s a = M.occ π s₀ t s a * M.r t s a
  rw [M.measure_obs_action_eq π s₀ t s a, ENNReal.toReal_ofReal (M.occ_nonneg π s₀ t s a)]

/-! ### The average of the sum is the sum of the averages -/

omit [DecidableEq S] in
theorem integrable_feedback (π : HistoryPolicy S A) (s₀ : S) (t : ℕ) :
    Integrable (IT.feedback t) (trajMeasure π.toAlgorithm (M.toEnvironment s₀)) :=
  Integrable.of_bound (IT.measurable_feedback t).aestronglyMeasurable M.R (by
    filter_upwards [M.abs_feedback_le π s₀ t] with ω hω
    rwa [Real.norm_eq_abs])

omit [DecidableEq S] in
theorem integral_norm_feedback_le (π : HistoryPolicy S A) (s₀ : S) (t : ℕ) :
    ∫ ω, ‖(M.γ : ℝ) ^ t * IT.feedback t ω‖ ∂(trajMeasure π.toAlgorithm (M.toEnvironment s₀)) ≤
      (M.γ : ℝ) ^ t * M.R := by
  have hb : ∀ᵐ ω ∂(trajMeasure π.toAlgorithm (M.toEnvironment s₀)),
      ‖‖(M.γ : ℝ) ^ t * IT.feedback t ω‖‖ ≤ (M.γ : ℝ) ^ t * M.R := by
    filter_upwards [M.abs_feedback_le π s₀ t] with ω hω
    rw [norm_norm, Real.norm_eq_abs, abs_mul, abs_pow, NNReal.abs_eq]
    exact mul_le_mul_of_nonneg_left hω (pow_nonneg M.gamma_nonneg t)
  calc ∫ ω, ‖(M.γ : ℝ) ^ t * IT.feedback t ω‖ ∂(trajMeasure π.toAlgorithm (M.toEnvironment s₀))
      ≤ ‖∫ ω, ‖(M.γ : ℝ) ^ t * IT.feedback t ω‖
          ∂(trajMeasure π.toAlgorithm (M.toEnvironment s₀))‖ := Real.le_norm_self _
    _ ≤ (M.γ : ℝ) ^ t * M.R * (trajMeasure π.toAlgorithm (M.toEnvironment s₀)).real Set.univ :=
      norm_integral_le_of_norm_le_const hb
    _ = (M.γ : ℝ) ^ t * M.R := by rw [probReal_univ, mul_one]

omit [DecidableEq S] in
/-- **L29. The average of the sum is the sum of the averages.**

In words. The value over random runs can be computed one time at a time. Average the reward of
each time over the runs, discount it, and add up.

Formula. `E[∑_t γ^t R_t] = ∑_t γ^t E[R_t]`.

Source. On paper this swap is usually made without comment. Here it holds because the rewards
are bounded by `R`, so the series of the averages of `γ^t |R_t|` is at most `R / (1 - γ)`. -/
theorem runValue_eq_tsum (π : HistoryPolicy S A) (s₀ : S) :
    M.runValue π s₀ = ∑' t, (M.γ : ℝ) ^ t *
      ∫ ω, IT.feedback t ω ∂(trajMeasure π.toAlgorithm (M.toEnvironment s₀)) := by
  have hint : ∀ t, Integrable (fun ω => (M.γ : ℝ) ^ t * IT.feedback t ω)
      (trajMeasure π.toAlgorithm (M.toEnvironment s₀)) :=
    fun t => (M.integrable_feedback π s₀ t).const_mul _
  have hsum : Summable fun t => ∫ ω, ‖(M.γ : ℝ) ^ t * IT.feedback t ω‖
      ∂(trajMeasure π.toAlgorithm (M.toEnvironment s₀)) :=
    Summable.of_nonneg_of_le (fun t => integral_nonneg fun ω => norm_nonneg _)
      (M.integral_norm_feedback_le π s₀)
      ((summable_geometric_of_lt_one M.gamma_nonneg M.gamma_lt_one).mul_right M.R)
  rw [runValue, ← integral_tsum_of_summable_integral_norm hint hsum]
  exact tsum_congr fun t => integral_const_mul _ _

/-- **T10. The two values agree.**

In words. The value of a policy as the average discounted reward over LML's random runs, the
definition on slide 64, is the value that goal 0 computes step by step from probabilities.

Formula. `E_runs[∑_t γ^t R_t] = ∑_t γ^t ∑_{s,a} p^π_t(s, a) r_t(s, a) = V^π(s₀)`.

Source. Slide 64 against goal 0's D13. On paper this is linearity of expectation (L28) together
with swapping the average and the infinite sum (L29). -/
theorem runValue_eq_histValue (π : HistoryPolicy S A) (s₀ : S) :
    M.runValue π s₀ = M.histValue π s₀ := by
  rw [M.runValue_eq_tsum, histValue]
  exact tsum_congr fun t => by rw [M.integral_feedback_eq π s₀ t]

end TimeVaryingMDP

end World

/-! ### Theorems A and B over random runs -/

section TheoremsAB

variable {S A : Type*} [Fintype S] [Fintype A] [Nonempty A]
  [MeasurableSpace S] [MeasurableSingletonClass S] [MeasurableSpace A] [MeasurableSingletonClass A]

namespace FiniteMDP

variable (M : FiniteMDP S A)

/-- **T11, Theorem A over random runs.**

In words. In an MDP, no policy, not even one that remembers the past, has a larger value over
random runs than `V*`.

Formula. `E_runs[∑_t γ^t R_t] ≤ V*(s₀)` for every policy that remembers the past.

Source. Slide 68, Theorem A, with the value of slide 64. Book Theorem 1.7. -/
theorem runValue_le_optV (π : HistoryPolicy S A) (s₀ : S) :
    M.toTimeVarying.runValue π s₀ ≤ M.optV s₀ := by
  classical
  rw [M.toTimeVarying.runValue_eq_histValue]
  exact M.histValue_le_optV π s₀

/-- **T11.** Over random runs, the optimal stationary policy reaches `V*`. -/
theorem runValue_optPolicy [DecidableEq A] (s₀ : S) :
    M.toTimeVarying.runValue (StationaryPolicy.ofDet M.optPolicy).toMarkov.toHistory s₀ =
      M.optV s₀ := by
  classical
  rw [M.toTimeVarying.runValue_eq_histValue]
  exact M.histValue_optPolicy s₀

/-- **T11.** `V*(s₀)` is the best value over random runs among all policies, which is the book's
own definition of the optimal value. -/
theorem optV_eq_iSup_runValue (s₀ : S) :
    M.optV s₀ = ⨆ π : HistoryPolicy S A, M.toTimeVarying.runValue π s₀ := by
  classical
  simp only [M.toTimeVarying.runValue_eq_histValue]
  exact M.optV_eq_iSup_histValue s₀

/-- **T11.** Theorem A over random runs, as an existence statement. Some stationary policy is
optimal among all policies, at every start state. -/
theorem exists_optimal_stationary_runs :
    ∃ π : StationaryPolicy S A, ∀ (s₀ : S) (σ : HistoryPolicy S A),
      M.toTimeVarying.runValue σ s₀ ≤ M.toTimeVarying.runValue π.toMarkov.toHistory s₀ := by
  classical
  obtain ⟨π, hπ⟩ := M.exists_optimal_stationary
  exact ⟨π, fun s₀ σ => by simpa only [M.toTimeVarying.runValue_eq_histValue] using hπ s₀ σ⟩

end FiniteMDP

namespace TimeVaryingMDP

variable (M : TimeVaryingMDP S A)

/-- **T11, Theorem B over random runs.**

In words. In a world that changes over time, no policy, not even one that remembers the past,
has a larger value over random runs than `V*_0`.

Formula. `E_runs[∑_t γ^t R_t] ≤ V*_0(s₀)` for every policy that remembers the past.

Source. Slide 73, Theorem B, with the value of slide 64. -/
theorem runValue_le_optValue (π : HistoryPolicy S A) (s₀ : S) :
    M.runValue π s₀ ≤ M.optValue 0 s₀ := by
  classical
  rw [M.runValue_eq_histValue]
  exact M.histValue_le_optValue π s₀

/-- **T11.** Over random runs, the optimal Markov policy reaches `V*_0`. -/
theorem runValue_greedyMarkov [DecidableEq A] (s₀ : S) :
    M.runValue M.greedyMarkov.toHistory s₀ = M.optValue 0 s₀ := by
  classical
  rw [M.runValue_eq_histValue]
  exact M.histValue_greedyMarkov s₀

/-- **T11.** Theorem B over random runs, as an existence statement. Some Markov policy is
optimal among all policies, at every start state. -/
theorem exists_optimal_markov_runs :
    ∃ μ : MarkovPolicy S A, ∀ (s₀ : S) (π : HistoryPolicy S A),
      M.runValue π s₀ ≤ M.runValue μ.toHistory s₀ := by
  classical
  obtain ⟨μ, hμ⟩ := M.exists_optimal_markov
  exact ⟨μ, fun s₀ π => by simpa only [M.runValue_eq_histValue] using hμ s₀ π⟩

end TimeVaryingMDP

end TheoremsAB

end Learning
