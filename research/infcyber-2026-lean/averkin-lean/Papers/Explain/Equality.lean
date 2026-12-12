import Papers.Explain.Composite

/-!
# Уточнённое условие равенства в оценке композиции

`D(p,h) = max_ω (p(ω) - h(ω))`, `F(p,h) = min 1 (1 - D(p,h))`.
В ненасыщенном режиме при неотрицательных дефицитах равенство
характеризуется общим максимизатором; при насыщении оно требует D(p,r)=1.
-/

namespace Explain

open Finset

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Максимальный дефицит `max_ω (p(ω) - h(ω))`. -/
noncomputable def D (p h : ι → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun ω => p ω - h ω)

/-- Значение дефицита в любом состоянии не превосходит максимума. -/
theorem le_D (p h : ι → ℝ) (ω : ι) : p ω - h ω ≤ D p h := by
  unfold D
  exact (Finset.le_sup'_iff (s := Finset.univ) (H := Finset.univ_nonempty)
    (f := fun ω => p ω - h ω)).2 ⟨ω, Finset.mem_univ _, le_rfl⟩

/-- Максимум дефицита достигается. -/
theorem exists_D (p h : ι → ℝ) : ∃ ω, p ω - h ω = D p h := by
  unfold D
  obtain ⟨ω, _, hω⟩ := Finset.exists_mem_eq_sup' (s := Finset.univ)
    (H := Finset.univ_nonempty) (f := fun ω => p ω - h ω)
  exact ⟨ω, hω.symm⟩

/-- Если все значения дефицита не превосходят `c`, то и максимум не превосходит. -/
theorem D_le {p h : ι → ℝ} {c : ℝ} (hc : ∀ ω, p ω - h ω ≤ c) : D p h ≤ c := by
  unfold D
  exact (Finset.sup'_le_iff (s := Finset.univ) (H := Finset.univ_nonempty)
    (f := fun ω => p ω - h ω)).2 (fun ω _ => hc ω)

/-- Функционал достаточности выражается через максимальный дефицит. -/
theorem F_eq_min (p h : ι → ℝ) (hp1 : ∀ ω, p ω ≤ 1) (hh : ∀ ω, 0 ≤ h ω) :
    F p h = min 1 (1 - D p h) := by
  apply le_antisymm
  · obtain ⟨ω₀, hω₀⟩ := exists_D p h
    have hle : F p h ≤ lukImp (p ω₀) (h ω₀) := F_le hp1 hh ω₀
    have hval : lukImp (p ω₀) (h ω₀) = min 1 (1 - D p h) := by
      unfold lukImp
      rw [← hω₀]
      have hr : 1 - p ω₀ + h ω₀ = 1 - (p ω₀ - h ω₀) := by ring
      rw [hr]
    exact hle.trans_eq hval
  · apply le_F
    intro ω
    have hω : p ω - h ω ≤ D p h := le_D p h ω
    unfold lukImp
    exact min_le_min (le_refl 1) (by linarith)

/-- Дефицит композиции не превосходит суммы дефицитов. -/
theorem D_add_le (p h r : ι → ℝ) : D p r ≤ D p h + D h r := by
  apply D_le
  intro ω
  have h1 : p ω - h ω ≤ D p h := le_D p h ω
  have h2 : h ω - r ω ≤ D h r := le_D h r ω
  linarith

/-- Если дефицит композиции достигается в состоянии `ω`, то равенство
`D(p,r) = D(p,h) + D(h,r)` равносильно тому, что `ω` максимизирует оба
слагаемых. -/
theorem D_eq_iff_common (p h r : ι → ℝ) {d1 d2 d12 : ℝ}
    (hb1 : ∀ ω, p ω - h ω ≤ d1) (hb2 : ∀ ω, h ω - r ω ≤ d2)
    (hb12 : ∀ ω, p ω - r ω ≤ d12) (wit : ∃ ω, p ω - r ω = d12) :
    d12 = d1 + d2 ↔ ∃ ω, p ω - h ω = d1 ∧ h ω - r ω = d2 := by
  constructor
  · intro heq
    obtain ⟨ω, hω⟩ := wit
    have h1 : p ω - h ω ≤ d1 := hb1 ω
    have h2 : h ω - r ω ≤ d2 := hb2 ω
    have hsum : (p ω - h ω) + (h ω - r ω) = d1 + d2 := by
      have h0 : (p ω - h ω) + (h ω - r ω) = p ω - r ω := by ring
      rw [h0, hω, heq]
    exact ⟨ω, by linarith, by linarith⟩
  · rintro ⟨ω, h1, h2⟩
    obtain ⟨ω₀, hω₀⟩ := wit
    have hle : ∀ ω', p ω' - r ω' ≤ d1 + d2 := by
      intro ω'
      have h1' : p ω' - h ω' ≤ d1 := hb1 ω'
      have h2' : h ω' - r ω' ≤ d2 := hb2 ω'
      linarith
    have hlow : d1 + d2 ≤ d12 := by
      have hpr : p ω - r ω = d1 + d2 := by rw [← h1, ← h2]; ring
      rw [← hpr]
      exact hb12 ω
    have hup : d12 ≤ d1 + d2 := by
      rw [← hω₀]
      exact hle ω₀
    linarith

/-- Ненасыщенный режим: при `0 ≤ d1, d2`, `d12 ≥ 0` и `d1 + d2 < 1`
оценка композиции достигается тогда и только тогда, когда `d12 = d1 + d2`. -/
theorem tight_nonsat {d1 d2 d12 : ℝ} (h1 : 0 ≤ d1) (h2 : 0 ≤ d2)
    (h12n : 0 ≤ d12) (hs : d1 + d2 < 1) (h12 : d12 ≤ d1 + d2) :
    min 1 (1 - d12) =
        max 0 (min 1 (1 - d1) + min 1 (1 - d2) - 1) ↔ d12 = d1 + d2 := by
  have hd1 : min 1 (1 - d1) = 1 - d1 := min_eq_right (by linarith)
  have hd2 : min 1 (1 - d2) = 1 - d2 := min_eq_right (by linarith)
  have hd12 : min 1 (1 - d12) = 1 - d12 := min_eq_right (by linarith)
  have hsum : (1 - d1) + (1 - d2) - 1 = 1 - (d1 + d2) := by ring
  have hpos : 0 ≤ 1 - (d1 + d2) := by linarith
  rw [hd1, hd2, hd12, hsum, max_eq_right hpos]
  constructor <;> intro h <;> linarith

/-- Режим насыщения: при `0 ≤ d1, d2`, `d12 ≥ 0`, `d1 + d2 ≥ 1` и `d12 ≤ 1`
оценка композиции достигается тогда и только тогда, когда `d12 = 1`. -/
theorem tight_sat {d1 d2 d12 : ℝ} (h1 : 0 ≤ d1) (h2 : 0 ≤ d2)
    (h12n : 0 ≤ d12) (h12le : d12 ≤ 1) (hs : 1 ≤ d1 + d2) :
    min 1 (1 - d12) =
        max 0 (min 1 (1 - d1) + min 1 (1 - d2) - 1) ↔ d12 = 1 := by
  have hd1 : min 1 (1 - d1) = 1 - d1 := min_eq_right (by linarith)
  have hd2 : min 1 (1 - d2) = 1 - d2 := min_eq_right (by linarith)
  have hd12 : min 1 (1 - d12) = 1 - d12 := min_eq_right (by linarith)
  have hsum : (1 - d1) + (1 - d2) - 1 ≤ 0 := by linarith
  rw [hd1, hd2, hd12, max_eq_left hsum]
  constructor <;> intro h <;> linarith

/-- Максимальный дефицит не превосходит единицы. -/
theorem D_le_one (p r : ι → ℝ) (hp1 : ∀ ω, p ω ≤ 1) (hr : ∀ ω, 0 ≤ r ω) :
    D p r ≤ 1 := by
  apply D_le
  intro ω
  linarith [hp1 ω, hr ω]

/-- Функционал достаточности равен `1 - max 0 D`. -/
theorem F_eq_one_sub (p h : ι → ℝ) (hp1 : ∀ ω, p ω ≤ 1) (hh : ∀ ω, 0 ≤ h ω) :
    F p h = 1 - max 0 (D p h) := by
  rw [F_eq_min p h hp1 hh]
  by_cases hD : 0 ≤ D p h
  · have hmax : max 0 (D p h) = D p h := max_eq_right hD
    have hmin : min 1 (1 - D p h) = 1 - D p h := min_eq_right (by linarith)
    rw [hmax, hmin]
  · have hneg : D p h < 0 := lt_of_not_ge hD
    have hmax : max 0 (D p h) = 0 := max_eq_left (le_of_lt hneg)
    have hmin : min 1 (1 - D p h) = 1 := min_eq_left (by linarith)
    rw [hmax, hmin]
    ring

/-- Оценка `max 0 (x+y) ≤ max 0 x + max 0 y`. -/
theorem max_zero_add (x y : ℝ) : max 0 (x + y) ≤ max 0 x + max 0 y := by
  by_cases h : x + y ≤ 0
  · rw [max_eq_left h]
    have hx : 0 ≤ max 0 x := le_max_left _ _
    have hy : 0 ≤ max 0 y := le_max_left _ _
    linarith
  · have hpos : 0 ≤ x + y := le_of_lt (lt_of_not_ge h)
    rw [max_eq_right hpos]
    have hx : x ≤ max 0 x := le_max_right _ _
    have hy : y ≤ max 0 y := le_max_right _ _
    linarith

/-- Арифметическое ядро в форме дополнений `a = max 0 d`. -/
theorem tight_a {a1 a2 a12 : ℝ} (h1 : 0 ≤ a1) (h2 : 0 ≤ a2) (h12n : 0 ≤ a12)
    (h12 : a12 ≤ a1 + a2) (h12le : a12 ≤ 1) (h1le : a1 ≤ 1) (h2le : a2 ≤ 1) :
    max 0 (1 - (a1 + a2)) = 1 - a12 ↔
      (a1 + a2 ≤ 1 ∧ a12 = a1 + a2) ∨ (1 ≤ a1 + a2 ∧ a12 = 1) := by
  by_cases hs : a1 + a2 < 1
  · have hpos : 0 ≤ 1 - (a1 + a2) := by linarith
    rw [max_eq_right hpos]
    constructor
    · intro h
      exact Or.inl ⟨le_of_lt hs, by linarith⟩
    · rintro (⟨_, hd⟩ | ⟨hge, _⟩)
      · rw [hd]
      · linarith
  · have hsge : 1 ≤ a1 + a2 := le_of_not_gt hs
    have hle0 : 1 - (a1 + a2) ≤ 0 := by linarith
    rw [max_eq_left hle0]
    constructor
    · intro h
      exact Or.inr ⟨hsge, by linarith⟩
    · rintro (⟨hlt, _⟩ | ⟨_, hd⟩)
      · linarith
      · rw [hd]
        ring

/-- **Общее условие равенства** без ограничений на знак дефицитов.
Оценка композиции достигается тогда и только тогда, когда либо сумма
дополнений `max 0 D` не превосходит единицы и дефицит композиции равен их
сумме, либо сумма не меньше единицы и дефицит композиции равен единице. -/
theorem comp_eq_iff_general (p h r : ι → ℝ)
    (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∀ ω, p ω ≤ 1)
    (hh0 : ∀ ω, 0 ≤ h ω) (hh1 : ∀ ω, h ω ≤ 1)
    (hr0 : ∀ ω, 0 ≤ r ω) (hr1 : ∀ ω, r ω ≤ 1) :
    lukT (F p h) (F h r) = F p r ↔
      (max 0 (D p h) + max 0 (D h r) ≤ 1 ∧
        max 0 (D p r) = max 0 (D p h) + max 0 (D h r)) ∨
      (1 ≤ max 0 (D p h) + max 0 (D h r) ∧ max 0 (D p r) = 1) := by
  have ha1n : 0 ≤ max 0 (D p h) := le_max_left _ _
  have ha2n : 0 ≤ max 0 (D h r) := le_max_left _ _
  have ha12n : 0 ≤ max 0 (D p r) := le_max_left _ _
  have hD1 : D p h ≤ 1 := D_le_one p h hp1 hh0
  have hD2 : D h r ≤ 1 := D_le_one h r hh1 hr0
  have hD12 : D p r ≤ 1 := D_le_one p r hp1 hr0
  have ha1le : max 0 (D p h) ≤ 1 := max_le (by norm_num) hD1
  have ha2le : max 0 (D h r) ≤ 1 := max_le (by norm_num) hD2
  have ha12le : max 0 (D p r) ≤ 1 := max_le (by norm_num) hD12
  have h12 : max 0 (D p r) ≤ max 0 (D p h) + max 0 (D h r) := by
    have hadd := D_add_le p h r
    have step1 : max 0 (D p r) ≤ max 0 (D p h + D h r) := by
      apply max_le
      · exact _root_.le_max_left (0 : ℝ) (D p h + D h r)
      · exact le_trans hadd (_root_.le_max_right (0 : ℝ) (D p h + D h r))
    have step2 : max 0 (D p h + D h r) ≤ max 0 (D p h) + max 0 (D h r) :=
      max_zero_add _ _
    linarith
  have hF1 := F_eq_one_sub p h hp1 hh0
  have hF2 := F_eq_one_sub h r hh1 hr0
  have hF3 := F_eq_one_sub p r hp1 hr0
  rw [hF1, hF2, hF3]
  unfold lukT
  have harg : (1 - max 0 (D p h)) + (1 - max 0 (D h r)) - 1 =
      1 - (max 0 (D p h) + max 0 (D h r)) := by ring
  rw [harg]
  exact tight_a ha1n ha2n ha12n h12 ha12le ha1le ha2le

end Explain
