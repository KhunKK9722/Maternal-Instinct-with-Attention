# Maternal Instinct simulation

Gridworld simulation with mother–child–threat dynamics, internal states, motivation selection, optional plasticity, and single-lineage evolution of motivation weights. It includes an interactive Pygame viewer, headless experiment runners, and plotting tools.

## Setup

```bash
python -m pip install numpy pandas matplotlib PyYAML pygame-ce pytest
```

## Run

| What | Command |
|------|---------|
| Interactive viewer | `python run_gridworld.py` |
| Viewer with evolved genome | `python -m core.ui.pygame_viewer --genome path/to/final_genome.json` |
| Passive survival lower bound | `python baseline_passive_lower_bound.py` |
| Single-lineage evolution | `python run_evolve_lineage.py` |
| Paired favoritism pedigree | `python run_favoritism_lineages.py --generations 100 --favoritism 0.4 --output-dir test_results/favoritism_70_30` |
| Headless rollout logging | `python headless_rollout_log.py --genome path/to/final_genome.json --seed 10000` |
| Compare plasticity rules | `python compare_plasticity_rules.py --genome path/to/genome.json` |
| Regression tests | `python -m pytest tests/` |

The single-lineage evolution runner and paired favoritism pedigree runner are separate experiments. The first selects one evolving lineage; the second compares no bias against the requested favoritism value across branching lineages. Each mother is simulated in a separate world with two children, and each surviving child inherits a mutated maternal-behavior genome. The pedigree runner starts each family close together and uses child hunger/warmth rates of 0.1 per tick (the wider world defaults remain 0.5). It starts with one threat per family; use `--threats 0` for a no-threat baseline. These settings are recorded in `run_config.json` and can be overridden with `--threats`, `--child-hunger-growth`, `--child-warmth-decay`, and `--threat-injury-per-tick`.

Ordinary child selection is weighted probabilistically by urgency and affinity. With equal needs, `--favoritism 0.4` gives a 70:30 expected preference, not a fixed quota; urgent survival needs override preference. The runner keeps all survivors and stops between generations if either condition reaches `--max-population` (default 64). Mothers begin protecting an unshielded child when a chasing threat is within 8 cells and stay beside the child while the threat is nearby. A mother may prioritize eating when her estimated energy deadline is sooner than the selected child's survival deadline and food is reachable within her reserve window. `lineage_population.csv` records ending maternal energy, food collection/eating and energy gain, and per-child unshielded threat-contact ticks.

In one previously observed seed-42 comparison, the no-bias founder mother reached zero energy and both children died after unshielded threat contact, while the favoritism founder family survived. This is one stochastic run, not evidence that favoritism generally improves survival.

Outputs (CSVs, JSON genomes, and figures) are written locally under `test_results/`, `result_experiment/`, or paths passed with `--output-dir` / `--out-dir`. Generated outputs and the thesis-report directory are excluded from the clean repository snapshot.

## Plot

| What | Command |
|------|---------|
| Single run log | `python plot_logged_run.py run_log.csv` |
| Aggregate rollout logs | `python plot_logged_run_aggregate.py --out-dir path/to/runs` |
| Lineage generations | `python plot_lineage_generations.py path/to/lineage_generations.csv` |
| Favoritism lineage comparison | `python plot_favoritism_lineages.py path/to/lineage_population.csv` |
| Lineage weight overlay | `python plot_lineage_weights_overlay.py --root path/to/runs` |
| Baldwin grid | `python plot_baldwin_grid.py --root path/to/runs` |
| Baldwin full grid | `python plot_baldwin_full_grid.py --root path/to/runs` |
| Baldwin heatmap | `python plot_baldwin_heatmap.py --csv path/to/summary.csv` |
| Threat schedule | `python plot_threat_schedule.py --root path/to/runs` |
| Weight drift | `python plot_weight_drift.py --glob "path/to/run_*.csv"` |
| TTD across seeds | `python plot_runlog_ttd_across_seeds.py --root path/to/runs` |
| Motivation fractions (alive) | `python plot_runlog_motivation_fractions_alive.py --root path/to/runs` |
| Checkpoint weights | `python plot_checkpoint_weights.py --root path/to/checkpoints` |
| Emergence summary | `python plot_emergence_summary.py --root path/to/runs` |
| Summarize lineage runs (CSV for plots) | `python summarize_lineage_runs.py --root path/to/runs` |

Most plot scripts accept `--help` for required paths and options.

## Repo layout

- `core/` — world loop, agents, policies, movement, configuration, Pygame UI
- `func/` — logging, pathfinding, baseline weight config
- `run_*.py`, `baseline_passive_lower_bound.py`, `headless_rollout_log.py`, `compare_plasticity_rules.py` — runners
- `plot_*.py`, `summarize_lineage_runs.py` — plotting and aggregation
