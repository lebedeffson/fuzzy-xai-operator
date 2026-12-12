import Mathlib

/-!
# Метрика согласованности объяснений и диагностический разрез

Взвешенная сумма псевдометрик `d_E = Σ β_s d_s` остаётся псевдометрикой
(раздел о мере расхождения), а диагностический разрез формально
эквивалентен взвешенному покрытию множеств.
-/

namespace Explain

open Finset

/-! ## Псевдометрика -/

/-- Псевдометрика: неотрицательность на диагонали, совпадение на диагонали,
симметрия и неравенство треугольника. -/
structure IsPseudo {α : Type*} (d : α → α → ℝ) : Prop where
  nonneg_diag : ∀ x, 0 ≤ d x x
  diag : ∀ x, d x x = 0
  symm : ∀ x y, d x y = d y x
  triangle : ∀ x y z, d x z ≤ d x y + d y z

/-- Взвешенная сумма псевдометрик с неотрицательными весами — псевдометрика. -/
theorem pseudo_weighted {ι α : Type*} [Fintype ι]
    (d : ι → α → α → ℝ) (β : ι → ℝ) (hβ0 : ∀ i, 0 ≤ β i)
    (hd : ∀ i, IsPseudo (d i)) :
    IsPseudo (fun x y => ∑ i, β i * d i x y) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x
    exact Finset.sum_nonneg (fun i _ => mul_nonneg (hβ0 i) ((hd i).nonneg_diag x))
  · intro x
    exact Finset.sum_eq_zero (fun i _ => by rw [(hd i).diag, mul_zero])
  · intro x y
    exact Finset.sum_congr rfl (fun i _ => by rw [(hd i).symm])
  · intro x y z
    have hterm : ∑ i, β i * d i x z ≤ ∑ i, (β i * d i x y + β i * d i y z) := by
      apply Finset.sum_le_sum
      intro i _
      have h := (hd i).triangle x y z
      nlinarith [hβ0 i, h]
    calc ∑ i, β i * d i x z ≤ ∑ i, (β i * d i x y + β i * d i y z) := hterm
      _ = ∑ i, β i * d i x y + ∑ i, β i * d i y z := by
        rw [Finset.sum_add_distrib]

/-! ## Диагностический разрез -/

/-- Набор действий `S` покрывает множество нарушений `U`. -/
def Covers {υ : Type*} {ι : Type*} (B : ι → Finset υ) (U : Finset υ) (S : Finset ι) : Prop :=
  ∀ u ∈ U, ∃ a ∈ S, u ∈ B a

/-- Стоимость набора действий. -/
def cost {ι : Type*} (c : ι → ℝ) (S : Finset ι) : ℝ := ∑ a ∈ S, c a

/-- Расширение покрытия сохраняет покрытие. -/
theorem Covers.mono {υ ι : Type*} {B : ι → Finset υ} {U : Finset υ} {S T : Finset ι}
    (h : Covers B U S) (hsub : S ⊆ T) : Covers B U T := by
  intro u hu
  obtain ⟨a, haS, hua⟩ := h u hu
  exact ⟨a, hsub haS, hua⟩

/-- Если каждое нарушение покрыто хотя бы одним действием, то множество
всех действий образует покрытие. -/
theorem covers_univ {υ ι : Type*} [Fintype ι] {B : ι → Finset υ} {U : Finset υ}
    (h : ∀ u ∈ U, ∃ a, u ∈ B a) : Covers B U Finset.univ := by
  intro u hu
  obtain ⟨a, ha⟩ := h u hu
  exact ⟨a, Finset.mem_univ a, ha⟩

/-- Диагностический разрез существует тогда и только тогда, когда каждое
нарушение покрыто хотя бы одним допустимым действием. -/
theorem exists_cut_iff {υ ι : Type*} [Fintype ι] {B : ι → Finset υ} {U : Finset υ} :
    (∃ S, Covers B U S) ↔ ∀ u ∈ U, ∃ a, u ∈ B a := by
  constructor
  · rintro ⟨S, hS⟩ u hu
    obtain ⟨a, _, hua⟩ := hS u hu
    exact ⟨a, hua⟩
  · intro h
    exact ⟨Finset.univ, covers_univ h⟩

/-- Стоимость покрытия неотрицательна при неотрицательных стоимостях. -/
theorem cost_nonneg {ι : Type*} {c : ι → ℝ} (hc : ∀ a, 0 ≤ c a) (S : Finset ι) :
    0 ≤ cost c S := by
  unfold cost
  exact Finset.sum_nonneg (fun a _ => hc a)

end Explain
