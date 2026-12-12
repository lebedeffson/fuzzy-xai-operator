import Mathlib

/-!
# Логическое ядро объяснительных операторов

Резидуированная структура на `[0,1]` (логика Лукасевича), функционал
семантической достаточности `F`, оценка достаточности композиции.
-/

namespace Explain

/-! ## Логика Лукасевича -/

/-- Треугольная норма Лукасевича: `T(a,b) = max(0, a+b-1)`. -/
def lukT (a b : ℝ) : ℝ := max 0 (a + b - 1)

/-- Резидуальная импликация: `a ⇒ b = min(1, 1-a+b)`. -/
def lukImp (a b : ℝ) : ℝ := min 1 (1 - a + b)

theorem lukT_comm (a b : ℝ) : lukT a b = lukT b a := by
  unfold lukT
  rw [add_comm]

/-- Ассоциативность T на `[0,1]`. -/
theorem lukT_assoc {a b c : ℝ} (ha : 0 ≤ a) (ha1 : a ≤ 1) (hb : 0 ≤ b) (hb1 : b ≤ 1)
    (hc : 0 ≤ c) (hc1 : c ≤ 1) : lukT (lukT a b) c = lukT a (lukT b c) := by
  unfold lukT
  simp only [max_def]
  split_ifs <;> linarith

/-- T неотрицательна. -/
theorem lukT_nonneg (a b : ℝ) : 0 ≤ lukT a b := by
  unfold lukT
  exact le_max_left 0 _

/-- T не превосходит единицы при аргументах из `[0,1]`. -/
theorem lukT_le_one {a b : ℝ} (ha : a ≤ 1) (hb : b ≤ 1) : lukT a b ≤ 1 := by
  unfold lukT
  exact max_le (by norm_num) (by linarith)

/-- Единица — нейтральный элемент T. -/
theorem lukT_one (a : ℝ) (ha : 0 ≤ a) : lukT 1 a = a := by
  unfold lukT
  have h : (1 : ℝ) + a - 1 = a := by ring
  rw [h, max_eq_right ha]

/-- `0 ⇒ b = 1` при `b ≥ 0`. -/
theorem lukImp_zero (b : ℝ) (hb : 0 ≤ b) : lukImp 0 b = 1 := by
  unfold lukImp
  exact min_eq_left (by linarith)

/-- Импликация равна единице тогда и только тогда, когда посылка не сильнее
заключения. -/
theorem lukImp_eq_one (a b : ℝ) : lukImp a b = 1 ↔ a ≤ b := by
  unfold lukImp
  constructor
  · intro h
    have h2 := min_le_right (1 : ℝ) (1 - a + b)
    rw [h] at h2
    linarith
  · intro h
    exact min_eq_left (by linarith)

/-- **Резидуация (сопряжённость)**: `T(a,b) ≤ c ↔ a ≤ (b ⇒ c)` на `[0,1]`. -/
theorem lukT_adj {a b c : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hb0 : 0 ≤ b)
    (hb1 : b ≤ 1) (hc0 : 0 ≤ c) (hc1 : c ≤ 1) :
    lukT a b ≤ c ↔ a ≤ lukImp b c := by
  unfold lukT lukImp
  constructor
  · intro h
    have h1 : a + b - 1 ≤ c := le_trans (le_max_right (0 : ℝ) (a + b - 1)) h
    have h2 : a ≤ 1 - b + c := by linarith
    exact le_min ha1 h2
  · intro h
    have h1 : a ≤ 1 - b + c := le_trans h (min_le_right 1 _)
    have h2 : a + b - 1 ≤ c := by linarith
    exact max_le hc0 h2

/-- Монотонность T по первому аргументу. -/
theorem lukT_mono {a a' b : ℝ} (h : a ≤ a') : lukT a b ≤ lukT a' b := by
  unfold lukT
  exact max_le_max (le_refl 0) (by linarith)

/-- Монотонность импликации по заключению. -/
theorem lukImp_mono_right {a b b' : ℝ} (h : b ≤ b') : lukImp a b ≤ lukImp a b' := by
  unfold lukImp
  exact min_le_min (le_refl 1) (by linarith)

/-- Транзитивность импликации: `T(a⇒b, b⇒c) ≤ (a⇒c)`. -/
theorem lukImp_trans {a b c : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hb0 : 0 ≤ b)
    (hb1 : b ≤ 1) (hc0 : 0 ≤ c) (hc1 : c ≤ 1) :
    lukT (lukImp a b) (lukImp b c) ≤ lukImp a c := by
  unfold lukT lukImp
  have hX : max 0 (min 1 (1 - a + b) + min 1 (1 - b + c) - 1) ≤ 1 - a + c := by
    apply max_le
    · linarith
    · have e1 : min 1 (1 - a + b) ≤ 1 - a + b := min_le_right _ _
      have e2 : min 1 (1 - b + c) ≤ 1 - b + c := min_le_right _ _
      linarith
  by_cases hY : 1 - a + c ≤ 1
  · rw [min_eq_right hY]
    exact hX
  · rw [min_eq_left (le_of_lt (lt_of_not_ge hY))]
    have e1 : min 1 (1 - a + b) ≤ 1 := min_le_left _ _
    have e2 : min 1 (1 - b + c) ≤ 1 := min_le_left _ _
    apply max_le (by norm_num)
    linarith

end Explain
