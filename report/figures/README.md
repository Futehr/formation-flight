# Figures

Put all images used by the report in this folder. LaTeX looks here first
and then in `../results/`, so the experiment outputs still work if the
`report/` folder sits inside the project repository.

## Made by `report/make_figures.py`

| File | Used in |
|---|---|
| `fig_pipeline.png` | Sec. 3, pipeline overview |
| `fig_map_day.png` | Sec. 7.2, map of the formations of 17 March |
| `fig_timing_example.png` | Sec. 7.2, execution of one triple |
| `fig_scenarios.png` | Sec. 7.4, risky vs. reliable pair |
| `fig_mm_convergence.png` | Sec. 7.6, MM convergence |
| `fig_closed_form.png` | Sec. 7.6, merge angle vs. closed form |

## Made by the experiments (`python run.py experiments`, written to `results/`)

| File | Used in |
|---|---|
| `e1_prediction.png` | Sec. 7.3, E1 |
| `e2_decisions.png` | Sec. 7.4, E2 |
| `e2_planned_vs_realised.png` | Sec. 7.4, E2 |
| `e3_sensitivity.png` | Sec. 7.5, E3 |
| `e5_decision_tuning.png` | Sec. 7.7, E5 |
| `e6_ablation.png` | Sec. 7.8, E6 |

## Optional

| File | Used in |
|---|---|
| `unibo_logo.png` | Title page (left out automatically if missing) |
