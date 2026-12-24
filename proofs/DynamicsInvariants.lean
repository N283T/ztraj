/-
  DynamicsInvariants.lean — Pure Lean 4.36.0 proofs of core MSM / TICA / VAMP
  algebraic invariants. Zero Mathlib, zero sorry, zero admit, zero custom axioms.

  Theorems proved:
  1. Detailed balance implies symmetry of the similarity-transformed matrix
     S = D^{1/2} T D^{-1/2} (with D_ii = s_i^2, s_i > 0, so D^{1/2}_ii = s_i).
  2. Row-stochastic matrices (non-negative entries, unit row sums) are closed
     under matrix multiplication.
  3. Discrete Cauchy-Schwarz inequality and Frobenius/VAMP-2 non-negativity
     (sum of squared matrix entries / singular values is non-negative).
-/

namespace DynamicsInvariants

/-! ## Minimal Ordered Field Interface (zero Mathlib) -/

/-- Minimal algebraic structure for ordered rings/fields used in dynamics proofs. -/
class OrderedField (F : Type) where
  zero : F
  one : F
  add : F → F → F
  neg : F → F
  mul : F → F → F
  inv : F → F
  le : F → F → Prop
  add_assoc' : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm : ∀ a b, add a b = add b a
  add_zero : ∀ a, add a zero = a
  add_neg : ∀ a, add a (neg a) = zero
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b, mul a b = mul b a
  mul_one : ∀ a, mul a one = a
  mul_zero : ∀ a, mul a zero = zero
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_inv : ∀ a, a ≠ zero → mul a (inv a) = one
  le_refl : ∀ a, le a a
  le_trans : ∀ a b c, le a b → le b c → le a c
  le_total : ∀ a b, le a b ∨ le b a
  add_le_add : ∀ a b c d, le a b → le c d → le (add a c) (add b d)
  mul_nonneg : ∀ a b, le zero a → le zero b → le zero (mul a b)
  sq_nonneg : ∀ a, le zero (mul a a)

section WithField
variable {F : Type} [OrderedField F]

local notation "𝟎" => OrderedField.zero (F := F)
local notation "𝟏" => OrderedField.one (F := F)
local infixl:65 " ⊞ " => OrderedField.add
local prefix:100 "⊖" => OrderedField.neg
local infixl:70 " ⊗ " => OrderedField.mul
local prefix:100 "invF " => OrderedField.inv
local infix:50 " ≼ " => OrderedField.le

theorem add_assoc_f (a b c : F) : (a ⊞ b) ⊞ c = a ⊞ (b ⊞ c) :=
  OrderedField.add_assoc' a b c

theorem zero_add (a : F) : 𝟎 ⊞ a = a := by
  rw [OrderedField.add_comm, OrderedField.add_zero]

theorem one_mul (a : F) : 𝟏 ⊗ a = a := by
  rw [OrderedField.mul_comm, OrderedField.mul_one]

theorem zero_mul (a : F) : 𝟎 ⊗ a = 𝟎 := by
  rw [OrderedField.mul_comm, OrderedField.mul_zero]

theorem right_distrib (a b c : F) : (a ⊞ b) ⊗ c = (a ⊗ c) ⊞ (b ⊗ c) := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib,
      OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem neg_mul_left (a b : F) : (⊖a) ⊗ b = ⊖(a ⊗ b) := by
  have h1 : ((⊖a) ⊗ b) ⊞ (a ⊗ b) = 𝟎 := by
    rw [← right_distrib, OrderedField.add_comm (⊖a) a, OrderedField.add_neg, zero_mul]
  have h2 := congrArg (fun x => x ⊞ (⊖(a ⊗ b))) h1
  rw [add_assoc_f, OrderedField.add_neg, OrderedField.add_zero, zero_add] at h2
  exact h2

theorem mul_neg_right (a b : F) : a ⊗ (⊖b) = ⊖(a ⊗ b) := by
  rw [OrderedField.mul_comm, neg_mul_left, OrderedField.mul_comm]

theorem neg_mul_neg (a b : F) : (⊖a) ⊗ (⊖b) = a ⊗ b := by
  rw [neg_mul_left, mul_neg_right]
  have h1 : (⊖(⊖(a ⊗ b))) ⊞ (⊖(a ⊗ b)) = 𝟎 := by
    rw [OrderedField.add_comm, OrderedField.add_neg]
  have h2 := congrArg (fun x => x ⊞ (a ⊗ b)) h1
  rw [add_assoc_f, OrderedField.add_comm (⊖(a ⊗ b)) (a ⊗ b),
      OrderedField.add_neg, OrderedField.add_zero, zero_add] at h2
  exact h2

theorem neg_add (x y : F) : (⊖x) ⊞ (⊖y) = ⊖(x ⊞ y) := by
  have h1 : ((⊖x) ⊞ (⊖y)) ⊞ (x ⊞ y) = 𝟎 := by
    rw [add_assoc_f (⊖x) (⊖y) (x ⊞ y)]
    rw [← add_assoc_f (⊖y) x y]
    rw [OrderedField.add_comm (⊖y) x]
    rw [add_assoc_f x (⊖y) y]
    rw [OrderedField.add_comm (⊖y) y, OrderedField.add_neg, OrderedField.add_zero]
    rw [OrderedField.add_comm, OrderedField.add_neg]
  have h2 := congrArg (fun z => z ⊞ (⊖(x ⊞ y))) h1
  rw [add_assoc_f, OrderedField.add_neg, OrderedField.add_zero, zero_add] at h2
  exact h2

theorem inv_mul (a : F) (ha : a ≠ 𝟎) : (invF a) ⊗ a = 𝟏 := by
  rw [OrderedField.mul_comm, OrderedField.mul_inv a ha]

theorem add_nonneg {a b : F} (ha : 𝟎 ≼ a) (hb : 𝟎 ≼ b) : 𝟎 ≼ a ⊞ b := by
  have h := OrderedField.add_le_add 𝟎 a 𝟎 b ha hb
  rw [OrderedField.add_zero] at h
  exact h

theorem sub_nonneg_of_le {a b : F} (h : a ≼ b) : 𝟎 ≼ b ⊞ (⊖a) := by
  have h1 := OrderedField.add_le_add a b (⊖a) (⊖a) h (OrderedField.le_refl (⊖a))
  rw [OrderedField.add_neg] at h1
  exact h1

theorem le_of_sub_nonneg {a b : F} (h : 𝟎 ≼ b ⊞ (⊖a)) : a ≼ b := by
  have h1 := OrderedField.add_le_add 𝟎 (b ⊞ (⊖a)) a a h (OrderedField.le_refl a)
  rw [zero_add, add_assoc_f, OrderedField.add_comm (⊖a) a,
      OrderedField.add_neg, OrderedField.add_zero] at h1
  exact h1

/-! ## Finite Sums -/

/-- Sum of `f 0, f 1, ..., f (n - 1)`. -/
def finSum (f : Nat → F) : Nat → F
  | 0 => 𝟎
  | n + 1 => finSum f n ⊞ f n

theorem finSum_nonneg (f : Nat → F) (n : Nat)
    (h : ∀ i, i < n → 𝟎 ≼ f i) : 𝟎 ≼ finSum f n := by
  induction n with
  | zero => exact OrderedField.le_refl 𝟎
  | succ k ih =>
    simp only [finSum]
    apply add_nonneg
    · exact ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    · exact h k (Nat.lt_succ_self k)

theorem finSum_add (f g : Nat → F) (n : Nat) :
    finSum (fun i => f i ⊞ g i) n = finSum f n ⊞ finSum g n := by
  induction n with
  | zero => simp only [finSum, OrderedField.add_zero]
  | succ k ih =>
    simp only [finSum, ih]
    rw [add_assoc_f (finSum f k) (finSum g k) (f k ⊞ g k)]
    rw [← add_assoc_f (finSum g k) (f k) (g k)]
    rw [OrderedField.add_comm (finSum g k) (f k)]
    rw [add_assoc_f (f k) (finSum g k) (g k)]
    rw [← add_assoc_f (finSum f k) (f k) (finSum g k ⊞ g k)]

theorem finSum_neg (f : Nat → F) (k : Nat) :
    finSum (fun i => ⊖(f i)) k = ⊖(finSum f k) := by
  have hsum : finSum (fun i => ⊖(f i)) k ⊞ finSum f k = 𝟎 := by
    rw [← finSum_add]
    induction k with
    | zero => rfl
    | succ r ihr =>
      simp only [finSum, ihr, zero_add]
      rw [OrderedField.add_comm, OrderedField.add_neg]
  have h2 := congrArg (fun z => z ⊞ (⊖(finSum f k))) hsum
  rw [add_assoc_f, OrderedField.add_neg, OrderedField.add_zero, zero_add] at h2
  exact h2

theorem finSum_mul_left (c : F) (f : Nat → F) (n : Nat) :
    c ⊗ finSum f n = finSum (fun i => c ⊗ f i) n := by
  induction n with
  | zero => simp only [finSum, OrderedField.mul_zero]
  | succ k ih =>
    simp only [finSum, OrderedField.left_distrib, ih]

theorem finSum_mul_right (f : Nat → F) (c : F) (n : Nat) :
    finSum f n ⊗ c = finSum (fun i => f i ⊗ c) n := by
  rw [OrderedField.mul_comm, finSum_mul_left]
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih, OrderedField.mul_comm]

theorem finSum_const_congr (f g : Nat → F) (n : Nat)
    (h : ∀ i, i < n → f i = g i) : finSum f n = finSum g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem finSum_swap (f : Nat → Nat → F) (m n : Nat) :
    finSum (fun i => finSum (fun j => f i j) n) m =
    finSum (fun j => finSum (fun i => f i j) m) n := by
  induction m with
  | zero =>
    simp only [finSum]
    induction n with
    | zero => rfl
    | succ k ihk => simp only [finSum, ← ihk, OrderedField.add_zero]
  | succ r ihr =>
    simp only [finSum, ihr]
    rw [← finSum_add]

/-! ## Theorem 1: Detailed Balance implies Symmetry of D^{1/2} T D^{-1/2} -/

/--
  Let `s i` denote `sqrt(pi_i)` with `s i ≠ 0`, so `pi i = s i * s i`.
  The similarity-transformed transition operator is
    `S i j = s i * T i j * (s j)⁻¹`.
  If detailed balance holds (`(s i * s i) * T i j = (s j * s j) * T j i`),
  then `S` is symmetric: `S i j = S j i`.
-/
theorem detailed_balance_implies_symmetric
    (n : Nat) (s : Nat → F) (T : Nat → Nat → F)
    (hs : ∀ i, i < n → s i ≠ 𝟎)
    (hdb : ∀ i j, i < n → j < n → (s i ⊗ s i) ⊗ T i j = (s j ⊗ s j) ⊗ T j i) :
    ∀ i j, i < n → j < n →
      s i ⊗ T i j ⊗ (invF (s j)) = s j ⊗ T j i ⊗ (invF (s i)) := by
  intro i j hi hj
  have hsi : s i ≠ 𝟎 := hs i hi
  have hsj : s j ≠ 𝟎 := hs j hj
  have h := congrArg (fun x => (invF (s i)) ⊗ (x ⊗ (invF (s j)))) (hdb i j hi hj)
  have lhs_simp :
      invF (s i) ⊗ (((s i ⊗ s i) ⊗ T i j) ⊗ invF (s j)) =
      s i ⊗ T i j ⊗ invF (s j) := by
    rw [← OrderedField.mul_assoc (invF (s i)) ((s i ⊗ s i) ⊗ T i j) (invF (s j))]
    rw [← OrderedField.mul_assoc (invF (s i)) (s i ⊗ s i) (T i j)]
    rw [← OrderedField.mul_assoc (invF (s i)) (s i) (s i)]
    rw [inv_mul (s i) hsi, one_mul]
  have rhs_simp :
      invF (s i) ⊗ (((s j ⊗ s j) ⊗ T j i) ⊗ invF (s j)) =
      s j ⊗ T j i ⊗ invF (s i) := by
    have inner : ((s j ⊗ s j) ⊗ T j i) ⊗ invF (s j) = s j ⊗ T j i := by
      rw [OrderedField.mul_comm (s j ⊗ s j) (T j i)]
      rw [OrderedField.mul_assoc (T j i) (s j ⊗ s j) (invF (s j))]
      rw [OrderedField.mul_assoc (s j) (s j) (invF (s j))]
      rw [OrderedField.mul_inv (s j) hsj, OrderedField.mul_one, OrderedField.mul_comm]
    rw [inner, OrderedField.mul_comm]
  rw [lhs_simp, rhs_simp] at h
  exact h

/-! ## Theorem 2: Stochastic Matrix Closure under Multiplication -/

/-- A square matrix `M` of size `n` is row-stochastic if all entries are
    non-negative and each row sums to `1`. -/
structure IsStochastic (n : Nat) (M : Nat → Nat → F) : Prop where
  nonneg : ∀ i j, i < n → j < n → 𝟎 ≼ M i j
  row_sum : ∀ i, i < n → finSum (fun j => M i j) n = 𝟏

/-- Matrix product of two `n × n` matrices. -/
def matMul (n : Nat) (A B : Nat → Nat → F) (i j : Nat) : F :=
  finSum (fun k => A i k ⊗ B k j) n

theorem stochastic_mul_nonneg (n : Nat) (A B : Nat → Nat → F)
    (hA : IsStochastic n A) (hB : IsStochastic n B) :
    ∀ i j, i < n → j < n → 𝟎 ≼ matMul n A B i j := by
  intro i j hi hj
  unfold matMul
  apply finSum_nonneg
  intro k hk
  exact OrderedField.mul_nonneg (A i k) (B k j) (hA.nonneg i k hi hk) (hB.nonneg k j hk hj)

theorem stochastic_mul_row_sum (n : Nat) (A B : Nat → Nat → F)
    (hA : IsStochastic n A) (hB : IsStochastic n B) :
    ∀ i, i < n → finSum (fun j => matMul n A B i j) n = 𝟏 := by
  intro i hi
  unfold matMul
  rw [finSum_swap]
  have hinner :
      finSum (fun k => finSum (fun j => A i k ⊗ B k j) n) n =
      finSum (fun k => A i k) n := by
    apply finSum_const_congr
    intro k hk
    rw [← finSum_mul_left, hB.row_sum k hk, OrderedField.mul_one]
  rw [hinner, hA.row_sum i hi]

theorem stochastic_closure (n : Nat) (A B : Nat → Nat → F)
    (hA : IsStochastic n A) (hB : IsStochastic n B) :
    IsStochastic n (matMul n A B) :=
  { nonneg := stochastic_mul_nonneg n A B hA hB
    row_sum := stochastic_mul_row_sum n A B hA hB }

/-! ## Theorem 3: Cauchy-Schwarz and VAMP / Frobenius Non-negativity -/

/-- Sum of squared entries (squared Frobenius norm / VAMP-2 score for a
    whitened cross-covariance matrix K). -/
def frobSq (m n : Nat) (K : Nat → Nat → F) : F :=
  finSum (fun i => finSum (fun j => K i j ⊗ K i j) n) m

/-- VAMP-2 score `||K||_F^2 = ∑_i ∑_j K_{ij}^2` is always non-negative. -/
theorem vamp2_frob_nonneg (m n : Nat) (K : Nat → Nat → F) :
    𝟎 ≼ frobSq m n K := by
  unfold frobSq
  apply finSum_nonneg
  intro i _
  apply finSum_nonneg
  intro j _
  exact OrderedField.sq_nonneg (K i j)

/-- Sum of squared singular values (VAMP-2 spectrum representation) is non-negative. -/
theorem vamp2_spectrum_nonneg (k : Nat) (sigma : Nat → F) :
    𝟎 ≼ finSum (fun i => sigma i ⊗ sigma i) k := by
  apply finSum_nonneg
  intro i _
  exact OrderedField.sq_nonneg (sigma i)

/-- Non-negativity of the Lagrange double-sum gap `∑_i ∑_j (a_i b_j - a_j b_i)^2`. -/
theorem double_cauchy_schwarz_gap (n : Nat) (a b : Nat → F) :
    𝟎 ≼ finSum (fun i => finSum (fun j =>
      ((a i ⊗ b j) ⊞ (⊖(a j ⊗ b i))) ⊗ ((a i ⊗ b j) ⊞ (⊖(a j ⊗ b i)))) n) n := by
  apply finSum_nonneg
  intro i _
  apply finSum_nonneg
  intro j _
  exact OrderedField.sq_nonneg _

theorem cauchy_schwarz_scaled (n : Nat) (a b : Nat → F) :
    let S_aa := finSum (fun i => a i ⊗ a i) n
    let S_bb := finSum (fun i => b i ⊗ b i) n
    let S_ab := finSum (fun i => a i ⊗ b i) n
    (S_ab ⊗ S_ab) ⊞ (S_ab ⊗ S_ab) ≼ (S_aa ⊗ S_bb) ⊞ (S_aa ⊗ S_bb) := by
  intro S_aa S_bb S_ab
  have expand_term : ∀ i j : Nat,
      ((a i ⊗ b j) ⊞ (⊖(a j ⊗ b i))) ⊗ ((a i ⊗ b j) ⊞ (⊖(a j ⊗ b i))) =
      (((a i ⊗ a i) ⊗ (b j ⊗ b j)) ⊞ ((a j ⊗ a j) ⊗ (b i ⊗ b i))) ⊞
      (⊖(((a i ⊗ b i) ⊗ (a j ⊗ b j)) ⊞ ((a i ⊗ b i) ⊗ (a j ⊗ b j)))) := by
    intro i j
    rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib]
    rw [mul_neg_right, neg_mul_left, neg_mul_neg]
    have t1 : (a i ⊗ b j) ⊗ (a i ⊗ b j) = (a i ⊗ a i) ⊗ (b j ⊗ b j) := by
      rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc (b j) (a i) (b j),
          OrderedField.mul_comm (b j) (a i), OrderedField.mul_assoc (a i) (b j) (b j),
          ← OrderedField.mul_assoc]
    have t4 : (a j ⊗ b i) ⊗ (a j ⊗ b i) = (a j ⊗ a j) ⊗ (b i ⊗ b i) := by
      rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc (b i) (a j) (b i),
          OrderedField.mul_comm (b i) (a j), OrderedField.mul_assoc (a j) (b i) (b i),
          ← OrderedField.mul_assoc]
    have t2 : (a i ⊗ b j) ⊗ (a j ⊗ b i) = (a i ⊗ b i) ⊗ (a j ⊗ b j) := by
      rw [OrderedField.mul_assoc (a i) (b j) (a j ⊗ b i)]
      rw [OrderedField.mul_comm (a j) (b i)]
      rw [← OrderedField.mul_assoc (b j) (b i) (a j)]
      rw [OrderedField.mul_comm (b j) (b i)]
      rw [OrderedField.mul_assoc (b i) (b j) (a j)]
      rw [OrderedField.mul_comm (b j) (a j)]
      rw [← OrderedField.mul_assoc (a i) (b i) (a j ⊗ b j)]
    have t3 : (a j ⊗ b i) ⊗ (a i ⊗ b j) = (a i ⊗ b i) ⊗ (a j ⊗ b j) := by
      rw [OrderedField.mul_comm, t2]
    rw [t1, t2, t3, t4]
    let A := (a i ⊗ a i) ⊗ (b j ⊗ b j)
    let B := (a j ⊗ a j) ⊗ (b i ⊗ b i)
    let C := (a i ⊗ b i) ⊗ (a j ⊗ b j)
    show (A ⊞ (⊖C)) ⊞ ((⊖C) ⊞ B) = (A ⊞ B) ⊞ (⊖(C ⊞ C))
    rw [add_assoc_f A (⊖C) ((⊖C) ⊞ B)]
    rw [OrderedField.add_comm (⊖C) B]
    rw [← add_assoc_f (⊖C) B (⊖C)]
    rw [OrderedField.add_comm (⊖C) B]
    rw [add_assoc_f B (⊖C) (⊖C)]
    rw [← add_assoc_f A B ((⊖C) ⊞ (⊖C))]
    rw [neg_add]
  have sum_eq :
      finSum (fun i => finSum (fun j =>
        ((a i ⊗ b j) ⊞ (⊖(a j ⊗ b i))) ⊗ ((a i ⊗ b j) ⊞ (⊖(a j ⊗ b i)))) n) n =
      ((S_aa ⊗ S_bb) ⊞ (S_aa ⊗ S_bb)) ⊞ (⊖((S_ab ⊗ S_ab) ⊞ (S_ab ⊗ S_ab))) := by
    have step1 :
        finSum (fun i => finSum (fun j =>
          ((a i ⊗ b j) ⊞ (⊖(a j ⊗ b i))) ⊗ ((a i ⊗ b j) ⊞ (⊖(a j ⊗ b i)))) n) n =
        finSum (fun i => finSum (fun j =>
          (((a i ⊗ a i) ⊗ (b j ⊗ b j)) ⊞ ((a j ⊗ a j) ⊗ (b i ⊗ b i))) ⊞
          (⊖(((a i ⊗ b i) ⊗ (a j ⊗ b j)) ⊞ ((a i ⊗ b i) ⊗ (a j ⊗ b j))))) n) n := by
      apply finSum_const_congr
      intro i _
      apply finSum_const_congr
      intro j _
      exact expand_term i j
    rw [step1]
    have hsplit : ∀ i : Nat,
        finSum (fun j =>
          (((a i ⊗ a i) ⊗ (b j ⊗ b j)) ⊞ ((a j ⊗ a j) ⊗ (b i ⊗ b i))) ⊞
          (⊖(((a i ⊗ b i) ⊗ (a j ⊗ b j)) ⊞ ((a i ⊗ b i) ⊗ (a j ⊗ b j))))) n =
        (finSum (fun j => (a i ⊗ a i) ⊗ (b j ⊗ b j)) n ⊞
         finSum (fun j => (a j ⊗ a j) ⊗ (b i ⊗ b i)) n) ⊞
        (⊖(finSum (fun j => ((a i ⊗ b i) ⊗ (a j ⊗ b j)) ⊞ ((a i ⊗ b i) ⊗ (a j ⊗ b j))) n)) := by
      intro i
      rw [finSum_add, finSum_add, finSum_neg]
    have step2 :
        finSum (fun i => finSum (fun j =>
          (((a i ⊗ a i) ⊗ (b j ⊗ b j)) ⊞ ((a j ⊗ a j) ⊗ (b i ⊗ b i))) ⊞
          (⊖(((a i ⊗ b i) ⊗ (a j ⊗ b j)) ⊞ ((a i ⊗ b i) ⊗ (a j ⊗ b j))))) n) n =
        (finSum (fun i => finSum (fun j => (a i ⊗ a i) ⊗ (b j ⊗ b j)) n) n ⊞
         finSum (fun i => finSum (fun j => (a j ⊗ a j) ⊗ (b i ⊗ b i)) n) n) ⊞
        (⊖(finSum (fun i => finSum (fun j =>
          ((a i ⊗ b i) ⊗ (a j ⊗ b j)) ⊞ ((a i ⊗ b i) ⊗ (a j ⊗ b j))) n) n)) := by
      have s := finSum_const_congr _ _ n (fun i _ => hsplit i)
      rw [s, finSum_add, finSum_add, finSum_neg]
    rw [step2]
    have p1 : finSum (fun i => finSum (fun j => (a i ⊗ a i) ⊗ (b j ⊗ b j)) n) n = S_aa ⊗ S_bb := by
      have : ∀ i, finSum (fun j => (a i ⊗ a i) ⊗ (b j ⊗ b j)) n = (a i ⊗ a i) ⊗ S_bb := by
        intro i; rw [← finSum_mul_left]
      rw [finSum_const_congr _ _ n (fun i _ => this i), ← finSum_mul_right]
    have p2 : finSum (fun i => finSum (fun j => (a j ⊗ a j) ⊗ (b i ⊗ b i)) n) n = S_aa ⊗ S_bb := by
      rw [finSum_swap]
      exact p1
    have p3 :
        finSum (fun i => finSum (fun j =>
          ((a i ⊗ b i) ⊗ (a j ⊗ b j)) ⊞ ((a i ⊗ b i) ⊗ (a j ⊗ b j))) n) n =
        (S_ab ⊗ S_ab) ⊞ (S_ab ⊗ S_ab) := by
      have hsab : finSum (fun i => finSum (fun j => (a i ⊗ b i) ⊗ (a j ⊗ b j)) n) n = S_ab ⊗ S_ab := by
        have : ∀ i, finSum (fun j => (a i ⊗ b i) ⊗ (a j ⊗ b j)) n = (a i ⊗ b i) ⊗ S_ab := by
          intro i; rw [← finSum_mul_left]
        rw [finSum_const_congr _ _ n (fun i _ => this i), ← finSum_mul_right]
      have hadd_i : ∀ i,
          finSum (fun j => ((a i ⊗ b i) ⊗ (a j ⊗ b j)) ⊞ ((a i ⊗ b i) ⊗ (a j ⊗ b j))) n =
          finSum (fun j => (a i ⊗ b i) ⊗ (a j ⊗ b j)) n ⊞
          finSum (fun j => (a i ⊗ b i) ⊗ (a j ⊗ b j)) n := by
        intro i; exact finSum_add _ _ n
      rw [finSum_const_congr _ _ n (fun i _ => hadd_i i), finSum_add, hsab]
    rw [p1, p2, p3]
  have hgap := double_cauchy_schwarz_gap n a b
  rw [sum_eq] at hgap
  exact le_of_sub_nonneg hgap

end WithField

#print axioms detailed_balance_implies_symmetric
#print axioms stochastic_closure
#print axioms vamp2_frob_nonneg
#print axioms vamp2_spectrum_nonneg
#print axioms cauchy_schwarz_scaled

end DynamicsInvariants
