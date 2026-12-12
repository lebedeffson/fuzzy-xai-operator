import Papers.Explain.Core

/-!
# Функционал семантической достаточности и композиция объяснений

`F(p,h) = inf_ω (p(ω) ⇒ h(ω))`, оценка достаточности композиции
`F(p,r) ≥ T(F(p,h), F(h,r))`, критерий полной достаточности,
теорема о вырожденном объяснении.
-/

namespace Explain

open Set

variable {ι : Type*} [Nonempty ι]

/-- Функционал семантической достаточности объяснения. -/
noncomputable def F (p h : ι → ℝ) : ℝ :=
  sInf (Set.range fun ω => lukImp (p ω) (h ω))

/-- Импликация неотрицательна при `a ≤ 1`, `b ≥ 0`. -/
theorem lukImp_nonneg {a b : ℝ} (ha1 : a ≤ 1) (hb : 0 ≤ b) : 0 ≤ lukImp a b := by
  unfold lukImp
  exact le_min (by norm_num) (by linarith)

/-- Импликация не превосходит единицы. -/
theorem lukImp_le_one (a b : ℝ) : lukImp a b ≤ 1 := by
  unfold lukImp
  exact min_le_left 1 _

/-- `F` не превосходит значения импликации в любом состоянии. -/
theorem F_le {p h : ι → ℝ} (hp1 : ∀ ω, p ω ≤ 1) (hh : ∀ ω, 0 ≤ h ω) (ω : ι) :
    F p h ≤ lukImp (p ω) (h ω) := by
  unfold F
  apply csInf_le
  · refine ⟨0, ?_⟩
    rintro _ ⟨ω', rfl⟩
    exact lukImp_nonneg (hp1 ω') (hh ω')
  · exact Set.mem_range_self ω

/-- Достаточно проверить нижнюю оценку поточечно. -/
theorem le_F {p h : ι → ℝ} {θ : ℝ}
    (hθ : ∀ ω, θ ≤ lukImp (p ω) (h ω)) : θ ≤ F p h := by
  unfold F
  apply le_csInf
  · exact Set.range_nonempty _
  · rintro _ ⟨ω, rfl⟩
    exact hθ ω

/-- `F` лежит в `[0,1]`. -/
theorem F_mem {p h : ι → ℝ} (hp1 : ∀ ω, p ω ≤ 1) (hh : ∀ ω, 0 ≤ h ω) :
    0 ≤ F p h ∧ F p h ≤ 1 := by
  constructor
  · apply le_F
    intro ω
    exact lukImp_nonneg (hp1 ω) (hh ω)
  · exact le_trans (F_le hp1 hh (Classical.arbitrary ι)) (lukImp_le_one _ _)

/-- Монотонность `T` по обоим аргументам. -/
theorem lukT_mono2 {a a' b b' : ℝ} (h1 : a ≤ a') (h2 : b ≤ b') :
    lukT a b ≤ lukT a' b' := by
  unfold lukT
  exact max_le_max (le_refl 0) (by linarith)

/-- **Оценка достаточности композиции**. -/
theorem F_comp (p h r : ι → ℝ)
    (hp : ∀ ω, 0 ≤ p ω) (hp1 : ∀ ω, p ω ≤ 1)
    (hh : ∀ ω, 0 ≤ h ω) (hh1 : ∀ ω, h ω ≤ 1)
    (hr : ∀ ω, 0 ≤ r ω) (hr1 : ∀ ω, r ω ≤ 1) :
    lukT (F p h) (F h r) ≤ F p r := by
  apply le_F
  intro ω
  have h1 : F p h ≤ lukImp (p ω) (h ω) := F_le hp1 hh ω
  have h2 : F h r ≤ lukImp (h ω) (r ω) := F_le hh1 hr ω
  have hmono : lukT (F p h) (F h r) ≤
      lukT (lukImp (p ω) (h ω)) (lukImp (h ω) (r ω)) := lukT_mono2 h1 h2
  have htrans : lukT (lukImp (p ω) (h ω)) (lukImp (h ω) (r ω)) ≤
      lukImp (p ω) (r ω) :=
    lukImp_trans (hp ω) (hp1 ω) (hh ω) (hh1 ω) (hr ω) (hr1 ω)
  exact le_trans hmono htrans

/-- **Полная достаточность**: `F = 1` тогда и только тогда, когда объясняющее
условие не превосходит объясняемое утверждение во всех состояниях. -/
theorem F_eq_one_iff (p h : ι → ℝ) (hp1 : ∀ ω, p ω ≤ 1) (hh : ∀ ω, 0 ≤ h ω) :
    F p h = 1 ↔ ∀ ω, p ω ≤ h ω := by
  constructor
  · intro hF ω
    have hle : F p h ≤ lukImp (p ω) (h ω) := F_le hp1 hh ω
    have hone : lukImp (p ω) (h ω) = 1 := by
      apply le_antisymm (lukImp_le_one _ _)
      rw [← hF]
      exact hle
    exact (lukImp_eq_one (p ω) (h ω)).1 hone
  · intro hpt
    apply le_antisymm _ _
    · have hle : F p h ≤ lukImp (p (Classical.arbitrary ι)) (h (Classical.arbitrary ι)) :=
        F_le hp1 hh (Classical.arbitrary ι)
      have hone : lukImp (p (Classical.arbitrary ι)) (h (Classical.arbitrary ι)) = 1 :=
        (lukImp_eq_one (p (Classical.arbitrary ι)) (h (Classical.arbitrary ι))).2
          (hpt (Classical.arbitrary ι))
      rw [hone] at hle
      exact hle
    · apply le_F
      intro ω
      have hone : lukImp (p ω) (h ω) = 1 :=
        (lukImp_eq_one (p ω) (h ω)).2 (hpt ω)
      rw [hone]

/-- **Вырожденное объяснение**: тождественно ложное условие формально
достаточно для любого утверждения. -/
theorem F_zero_left (h : ι → ℝ) (hh : ∀ ω, 0 ≤ h ω) :
    F (fun _ => (0 : ℝ)) h = 1 := by
  apply le_antisymm _ _
  · have hle : F (fun _ => (0 : ℝ)) h ≤ lukImp 0 (h (Classical.arbitrary ι)) :=
      F_le (p := fun _ => (0 : ℝ)) (h := h) (fun _ => by norm_num) hh
        (Classical.arbitrary ι)
    rw [lukImp_zero _ (hh (Classical.arbitrary ι))] at hle
    exact hle
  · apply le_F
    intro ω
    rw [lukImp_zero _ (hh ω)]

/-- Монотонность `F` по заключению. -/
theorem F_mono_right {p h h' : ι → ℝ} (hp1 : ∀ ω, p ω ≤ 1) (hh : ∀ ω, 0 ≤ h ω)
    (hh' : ∀ ω, 0 ≤ h' ω) (hle : ∀ ω, h ω ≤ h' ω) : F p h ≤ F p h' := by
  apply le_F
  intro ω
  have h1 : F p h ≤ lukImp (p ω) (h ω) := F_le hp1 hh ω
  have h2 : lukImp (p ω) (h ω) ≤ lukImp (p ω) (h' ω) := lukImp_mono_right (hle ω)
  exact le_trans h1 h2

/-- Оценка для трёхзвенной цепочки объяснений. -/
theorem F_comp3 (p h r s : ι → ℝ)
    (hp : ∀ ω, 0 ≤ p ω) (hp1 : ∀ ω, p ω ≤ 1)
    (hh : ∀ ω, 0 ≤ h ω) (hh1 : ∀ ω, h ω ≤ 1)
    (hr : ∀ ω, 0 ≤ r ω) (hr1 : ∀ ω, r ω ≤ 1)
    (hs : ∀ ω, 0 ≤ s ω) (hs1 : ∀ ω, s ω ≤ 1) :
    lukT (lukT (F p h) (F h r)) (F r s) ≤ F p s := by
  have h1 : lukT (F p h) (F h r) ≤ F p r :=
    F_comp p h r hp hp1 hh hh1 hr hr1
  have h4 : lukT (lukT (F p h) (F h r)) (F r s) ≤ lukT (F p r) (F r s) :=
    lukT_mono2 h1 (le_refl _)
  have h5 : lukT (F p r) (F r s) ≤ F p s :=
    F_comp p r s hp hp1 hr hr1 hs hs1
  exact le_trans h4 h5

end Explain
