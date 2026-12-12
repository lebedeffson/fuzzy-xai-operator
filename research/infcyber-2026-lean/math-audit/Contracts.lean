import Papers

namespace Explain.Audit

theorem F_threshold_iff {ι : Type*} [Nonempty ι] (p h : ι → ℝ)
    (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∀ ω, p ω ≤ 1)
    (hh0 : ∀ ω, 0 ≤ h ω) (hh1 : ∀ ω, h ω ≤ 1)
    (θ : ℝ) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) :
    θ ≤ F p h ↔ ∀ ω, lukT θ (p ω) ≤ h ω := by
  constructor
  · intro hθ ω
    exact (lukT_adj hθ0 hθ1 (hp0 ω) (hp1 ω) (hh0 ω) (hh1 ω)).2
      (le_trans hθ (F_le hp1 hh0 ω))
  · intro hpt
    apply le_F
    intro ω
    exact (lukT_adj hθ0 hθ1 (hp0 ω) (hp1 ω) (hh0 ω) (hh1 ω)).1 (hpt ω)

theorem F_lower_bounds_comp {ι : Type*} [Nonempty ι] (p h r : ι → ℝ)
    (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∀ ω, p ω ≤ 1)
    (hh0 : ∀ ω, 0 ≤ h ω) (hh1 : ∀ ω, h ω ≤ 1)
    (hr0 : ∀ ω, 0 ≤ r ω) (hr1 : ∀ ω, r ω ≤ 1)
    (θ₁ θ₂ : ℝ) (h₁ : θ₁ ≤ F p h) (h₂ : θ₂ ≤ F h r) :
    lukT θ₁ θ₂ ≤ F p r := by
  exact le_trans (lukT_mono2 h₁ h₂) (F_comp p h r hp0 hp1 hh0 hh1 hr0 hr1)

theorem F_le_restrict {α β : Type*} [Nonempty α] [Nonempty β]
    (p h : α → ℝ) (f : β → α)
    (hp1 : ∀ ω, p ω ≤ 1) (hh0 : ∀ ω, 0 ≤ h ω) :
    F p h ≤ F (p ∘ f) (h ∘ f) := by
  apply le_F
  intro ω
  exact F_le hp1 hh0 (f ω)

theorem pseudo_nonneg {α : Type*} {d : α → α → ℝ}
    (hd : IsPseudo d) (x y : α) : 0 ≤ d x y := by
  have ht := hd.triangle x y x
  rw [hd.diag x, hd.symm y x] at ht
  linarith

end Explain.Audit

#print axioms Explain.Audit.F_threshold_iff
#print axioms Explain.Audit.F_lower_bounds_comp
#print axioms Explain.Audit.F_le_restrict
#print axioms Explain.Audit.pseudo_nonneg
