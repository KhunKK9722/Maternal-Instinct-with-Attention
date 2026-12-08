"""Compare inherited maternal-behavior lineages with and without favoritism.

Each mother is evaluated in a separate two-child world. Every surviving child
inherits a mutated copy of its mother's motivation genome and can become a
mother in the next generation. The full surviving population is retained unless
the safety limit is exceeded, in which case the run stops between generations.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass

import numpy as np

from core.seed import init_seed
from core.world import World
from run_evolve_lineage import baseline_zero_motivation_genome, mutate_genome


DEFAULT_GENERATIONS = 100
DEFAULT_MAX_POPULATION = 64
DEFAULT_MAX_TICKS = 1000
DEFAULT_MUTATION_SIGMA = 0.05
DEFAULT_CHILD_HUNGER_GROWTH = 0.1
DEFAULT_CHILD_WARMTH_DECAY = 0.1
DEFAULT_THREATS = 1
DEFAULT_THREAT_INJURY_PER_TICK = 4.0
DEFAULT_SEED = 42
DEFAULT_OUTPUT_DIR = "test_results/favoritism_lineages"

GENOME_COLUMNS = [
    f"u_{group}_{key}"
    for group, keys in (
        ("forage", ("child_hunger", "energy_deficit", "low_fear")),
        ("care", ("child_warmth", "closeness_deficit", "bonding")),
        ("self", ("fatigue", "fear", "stress")),
        ("protect", ("child_injury", "fear", "closeness_deficit", "bonding")),
    )
    for key in keys
]

CSV_FIELDS = [
    "row_type",
    "condition",
    "favoritism",
    "generation",
    "node_id",
    "parent_node_id",
    "path",
    "population_before",
    "population_after",
    "offspring_count",
    "safety_limit_hit",
    "mother_ttd_norm",
    "mother_energy_end",
    "mother_food_eaten_count",
    "mother_food_collected_count",
    "mother_food_energy_gained",
    "mother_food_inventory_end",
    "c0_survived",
    "c1_survived",
    "c0_ttd_norm",
    "c1_ttd_norm",
    "c0_injury",
    "c1_injury",
    "c0_threat_contact_ticks",
    "c1_threat_contact_ticks",
    "c0_hunger",
    "c1_hunger",
    "c0_warmth",
    "c1_warmth",
    "c0_care_actions",
    "c1_care_actions",
    "c0_feed_actions",
    "c1_feed_actions",
    "care_c0_share",
    "mean_child_survival",
    "mean_child_ttd_norm",
    "care_protect_weight_mean",
    "forage_self_weight_mean",
    "frac_forage",
    "frac_care",
    "frac_self",
    "frac_protect",
    *GENOME_COLUMNS,
]


@dataclass
class Individual:
    node_id: int
    genome: dict


def _derived_seed(master_seed: int, generation: int, node_id: int, stream: int = 0) -> int:
    return int(
        (
            master_seed
            + 1_000_003 * (generation + 1)
            + 97_409 * (node_id + 1)
            + 65_537 * stream
        )
        % (2**32 - 1)
    )


def _node_path(node_id: int) -> str:
    if node_id == 0:
        return "root"
    return bin(node_id + 1)[3:].replace("0", "L").replace("1", "R")


def _genome_summary(genome: dict) -> tuple[float, float]:
    care_protect = [
        *genome["care"].values(),
        *genome["protect"].values(),
    ]
    forage_self = [
        *genome["forage"].values(),
        *genome["self"].values(),
    ]
    return float(np.mean(care_protect)), float(np.mean(forage_self))


def _flatten_genome(genome: dict) -> dict[str, float]:
    return {
        f"u_{group}_{key}": float(value)
        for group, weights in genome.items()
        for key, value in weights.items()
    }


def _run_family(
    individual: Individual,
    *,
    condition: str,
    favoritism: float,
    generation: int,
    seed: int,
    max_ticks: int,
    grid_w: int,
    grid_h: int,
    num_threats: int,
    food_start: int,
    food_spawn_interval: int,
    food_spawn_n: int,
    child_hunger_growth: float,
    child_warmth_decay: float,
    threat_injury_per_tick: float,
) -> tuple[dict, list[bool]]:
    init_seed(seed)
    rng = np.random.RandomState(seed)

    grid_positions = [
        (x, y) for x in range(grid_w) for y in range(grid_h)
    ]
    mother_start = grid_positions[int(rng.randint(len(grid_positions)))]
    nearby_child_positions = [
        position
        for position in grid_positions
        if position != mother_start
        and max(
            abs(position[0] - mother_start[0]),
            abs(position[1] - mother_start[1]),
        )
        <= 2
    ]
    if len(nearby_child_positions) < 2:
        nearby_child_positions = [
            position for position in grid_positions if position != mother_start
        ]
    child_indices = rng.choice(len(nearby_child_positions), size=2, replace=False)
    child_starts = [
        nearby_child_positions[int(index)] for index in child_indices
    ]

    occupied_positions = {mother_start, *child_starts}
    available_positions = [
        position for position in grid_positions if position not in occupied_positions
    ]
    safe_threat_positions = [
        position
        for position in available_positions
        if all(
            max(abs(position[0] - x), abs(position[1] - y)) > 2
            for x, y in occupied_positions
        )
    ]
    if not safe_threat_positions:
        safe_threat_positions = available_positions
    threat_pool = safe_threat_positions or grid_positions
    threat_indices = rng.choice(
        len(threat_pool),
        size=num_threats,
        replace=num_threats > len(threat_pool),
    )
    threat_starts = [threat_pool[int(index)] for index in threat_indices]
    occupied_positions.update(threat_starts)

    food_pool = [
        position for position in grid_positions if position not in occupied_positions
    ]
    if not food_pool:
        food_pool = grid_positions
    food_indices = rng.choice(
        len(food_pool),
        size=food_start,
        replace=food_start > len(food_pool),
    )
    food_positions = [food_pool[int(index)] for index in food_indices]

    world = World(
        grid_w=grid_w,
        grid_h=grid_h,
        mother_starts=[mother_start],
        child_start=child_starts,
        food_positions=food_positions,
        threat_starts=threat_starts,
        seed=seed,
        day_step=100,
        plasticity_rule=None,
        food_spawn_interval=food_spawn_interval,
        food_spawn_n=food_spawn_n,
        use_fixed_weights=True,
        baseline_weights=individual.genome,
        favoritism=favoritism,
        child_hunger_growth=child_hunger_growth,
        child_warmth_decay=child_warmth_decay,
        threat_injury_per_tick=threat_injury_per_tick,
    )

    mother = world.mothers[0]
    children = list(world.children)
    death_ticks: list[int | None] = [None, None]
    motivation_counts = {"Forage": 0, "Care": 0, "Self": 0, "Protect": 0}
    mother_death_tick = None

    for _ in range(max_ticks):
        world.step()
        tick = world.tick

        if mother.is_alive():
            motivation = getattr(mother, "selected_motivation", None)
            if motivation in motivation_counts:
                motivation_counts[motivation] += 1

        for index, child in enumerate(children):
            if death_ticks[index] is None and not child.is_alive():
                death_ticks[index] = tick

        if mother_death_tick is None and not mother.is_alive():
            mother_death_tick = tick

        if mother_death_tick is not None and all(
            death_tick is not None for death_tick in death_ticks
        ):
            break

    if mother_death_tick is None:
        mother_death_tick = max_ticks
    child_death_ticks = [
        max_ticks if death_tick is None else death_tick
        for death_tick in death_ticks
    ]
    child_survived = [child.is_alive() for child in children]
    child_ttd = [
        float(death_tick) / max_ticks
        for death_tick in child_death_ticks
    ]

    care_counts = mother.child_action_counts["care"]
    feed_counts = mother.child_action_counts["feed"]
    c0_care = int(care_counts.get(children[0].id, 0))
    c1_care = int(care_counts.get(children[1].id, 0))
    c0_feed = int(feed_counts.get(children[0].id, 0))
    c1_feed = int(feed_counts.get(children[1].id, 0))
    total_care_actions = c0_care + c1_care
    care_c0_share = (
        float(c0_care) / total_care_actions if total_care_actions else float("nan")
    )

    care_protect_mean, forage_self_mean = _genome_summary(individual.genome)
    total_motivation_ticks = max(1, sum(motivation_counts.values()))
    record = {
        "row_type": "family",
        "condition": condition,
        "favoritism": favoritism,
        "generation": generation,
        "node_id": individual.node_id,
        "parent_node_id": (
            "" if individual.node_id == 0 else (individual.node_id - 1) // 2
        ),
        "path": _node_path(individual.node_id),
        "mother_ttd_norm": float(mother_death_tick) / max_ticks,
        "mother_energy_end": float(mother.energy),
        "mother_food_eaten_count": int(mother.food_eaten_count),
        "mother_food_collected_count": int(mother.food_collected_count),
        "mother_food_energy_gained": float(mother.food_energy_gained),
        "mother_food_inventory_end": int(mother.food_inventory),
        "c0_survived": int(child_survived[0]),
        "c1_survived": int(child_survived[1]),
        "c0_ttd_norm": child_ttd[0],
        "c1_ttd_norm": child_ttd[1],
        "c0_injury": float(children[0].injury),
        "c1_injury": float(children[1].injury),
        "c0_threat_contact_ticks": int(children[0].threat_contact_ticks),
        "c1_threat_contact_ticks": int(children[1].threat_contact_ticks),
        "c0_hunger": float(children[0].hunger),
        "c1_hunger": float(children[1].hunger),
        "c0_warmth": float(children[0].warmth),
        "c1_warmth": float(children[1].warmth),
        "c0_care_actions": c0_care,
        "c1_care_actions": c1_care,
        "c0_feed_actions": c0_feed,
        "c1_feed_actions": c1_feed,
        "care_c0_share": care_c0_share,
        "mean_child_survival": float(np.mean(child_survived)),
        "mean_child_ttd_norm": float(np.mean(child_ttd)),
        "care_protect_weight_mean": care_protect_mean,
        "forage_self_weight_mean": forage_self_mean,
        "frac_forage": motivation_counts["Forage"] / total_motivation_ticks,
        "frac_care": motivation_counts["Care"] / total_motivation_ticks,
        "frac_self": motivation_counts["Self"] / total_motivation_ticks,
        "frac_protect": motivation_counts["Protect"] / total_motivation_ticks,
    }
    record.update(_flatten_genome(individual.genome))
    return record, child_survived


def _advance_population(
    population: list[Individual],
    *,
    condition: str,
    favoritism: float,
    generation: int,
    master_seed: int,
    max_ticks: int,
    grid_w: int,
    grid_h: int,
    num_threats: int,
    food_start: int,
    food_spawn_interval: int,
    food_spawn_n: int,
    child_hunger_growth: float,
    child_warmth_decay: float,
    threat_injury_per_tick: float,
    mutation_sigma: float,
) -> tuple[list[Individual], list[dict], dict]:
    next_population: list[Individual] = []
    family_rows: list[dict] = []

    for individual in sorted(population, key=lambda member: member.node_id):
        episode_seed = _derived_seed(
            master_seed, generation, individual.node_id
        )
        row, children_survived = _run_family(
            individual,
            condition=condition,
            favoritism=favoritism,
            generation=generation,
            seed=episode_seed,
            max_ticks=max_ticks,
            grid_w=grid_w,
            grid_h=grid_h,
            num_threats=num_threats,
            food_start=food_start,
            food_spawn_interval=food_spawn_interval,
            food_spawn_n=food_spawn_n,
            child_hunger_growth=child_hunger_growth,
            child_warmth_decay=child_warmth_decay,
            threat_injury_per_tick=threat_injury_per_tick,
        )

        offspring_count = 0
        for child_index, survived in enumerate(children_survived):
            if not survived:
                continue
            child_node_id = individual.node_id * 2 + child_index + 1
            mutation_seed = _derived_seed(
                master_seed, generation, individual.node_id, child_index + 1
            )
            child_genome = mutate_genome(
                individual.genome,
                np.random.RandomState(mutation_seed),
                mutation_sigma,
            )
            next_population.append(Individual(child_node_id, child_genome))
            offspring_count += 1

        row["offspring_count"] = offspring_count
        family_rows.append(row)

    care0 = sum(int(row["c0_care_actions"]) for row in family_rows)
    care1 = sum(int(row["c1_care_actions"]) for row in family_rows)
    feed0 = sum(int(row["c0_feed_actions"]) for row in family_rows)
    feed1 = sum(int(row["c1_feed_actions"]) for row in family_rows)
    total_care_actions = care0 + care1
    summary = {
        "row_type": "generation",
        "condition": condition,
        "favoritism": favoritism,
        "generation": generation,
        "population_before": len(population),
        "population_after": len(next_population),
        "offspring_count": len(next_population),
        "safety_limit_hit": 0,
        "mean_child_survival": (
            float(np.mean([row["mean_child_survival"] for row in family_rows]))
            if family_rows
            else float("nan")
        ),
        "mean_child_ttd_norm": (
            float(np.mean([row["mean_child_ttd_norm"] for row in family_rows]))
            if family_rows
            else float("nan")
        ),
        "care_c0_share": (
            float(care0) / total_care_actions if total_care_actions else float("nan")
        ),
        "c0_care_actions": care0,
        "c1_care_actions": care1,
        "c0_feed_actions": feed0,
        "c1_feed_actions": feed1,
    }
    return next_population, family_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare no-bias and favoritism in a branching maternal-behavior lineage."
        )
    )
    parser.add_argument("--generations", type=int, default=DEFAULT_GENERATIONS)
    parser.add_argument(
        "--favoritism",
        type=float,
        default=0.4,
        help=(
            "C0 preference in [-0.95, 0.95]; +0.4 gives 70:30 expected "
            "selection when needs are equal. Urgent needs override it."
        ),
    )
    parser.add_argument(
        "--max-population",
        type=int,
        default=DEFAULT_MAX_POPULATION,
        help="Safety ceiling per condition; stop and save rather than cull survivors.",
    )
    parser.add_argument("--max-ticks", type=int, default=DEFAULT_MAX_TICKS)
    parser.add_argument("--mutation-sigma", type=float, default=DEFAULT_MUTATION_SIGMA)
    parser.add_argument(
        "--child-hunger-growth",
        type=float,
        default=DEFAULT_CHILD_HUNGER_GROWTH,
        help="Hunger gained per child per tick (default 0.1; other worlds default to 0.5).",
    )
    parser.add_argument(
        "--child-warmth-decay",
        type=float,
        default=DEFAULT_CHILD_WARMTH_DECAY,
        help="Warmth lost per child per tick (default 0.1; other worlds default to 0.5).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--grid-w", type=int, default=12)
    parser.add_argument("--grid-h", type=int, default=12)
    parser.add_argument(
        "--threats",
        type=int,
        default=DEFAULT_THREATS,
        help="Threats per family world (default 1; set 0 for a no-threat baseline).",
    )
    parser.add_argument(
        "--threat-injury-per-tick",
        type=float,
        default=DEFAULT_THREAT_INJURY_PER_TICK,
        help="Injury from direct threat contact per tick (default 4.0).",
    )
    parser.add_argument("--food-start", type=int, default=0)
    parser.add_argument("--food-spawn-interval", type=int, default=20)
    parser.add_argument("--food-spawn-n", type=int, default=1)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if args.generations < 1:
        parser.error("--generations must be at least 1")
    if args.max_population < 1:
        parser.error("--max-population must be at least 1")
    if args.max_ticks < 1:
        parser.error("--max-ticks must be at least 1")
    if not 0.0 <= args.mutation_sigma:
        parser.error("--mutation-sigma must be >= 0")
    if not -0.95 <= args.favoritism <= 0.95:
        parser.error("--favoritism must be in [-0.95, 0.95]")
    if args.grid_w < 2 or args.grid_h < 2:
        parser.error("--grid-w and --grid-h must be at least 2")
    if args.threats < 0 or args.food_start < 0 or args.food_spawn_n < 0:
        parser.error("--threats, --food-start, and --food-spawn-n must be >= 0")
    if (
        not np.isfinite(args.threat_injury_per_tick)
        or args.threat_injury_per_tick < 0
    ):
        parser.error("--threat-injury-per-tick must be finite and >= 0")
    if args.food_spawn_interval < 1:
        parser.error("--food-spawn-interval must be at least 1")
    if args.child_hunger_growth < 0:
        parser.error("--child-hunger-growth must be >= 0")
    if args.child_warmth_decay < 0:
        parser.error("--child-warmth-decay must be >= 0")

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "lineage_population.csv")
    config_path = os.path.join(output_dir, "run_config.json")
    if os.path.exists(csv_path) or os.path.exists(config_path):
        parser.error(
            f"output already exists in {output_dir}; choose a new --output-dir "
            "to avoid overwriting a previous run"
        )

    config = vars(args).copy()
    config["conditions"] = {"no_bias": 0.0, "favoritism": args.favoritism}
    config["population_limit_scope"] = "per condition"
    with open(config_path, "x", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)
        config_file.write("\n")

    populations = {
        "no_bias": [Individual(0, baseline_zero_motivation_genome())],
        "favoritism": [Individual(0, baseline_zero_motivation_genome())],
    }
    favoritism_by_condition = {
        "no_bias": 0.0,
        "favoritism": args.favoritism,
    }
    safety_stop = False

    with open(csv_path, "x", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        output_file.flush()
        os.fsync(output_file.fileno())

        for generation in range(args.generations):
            rows_to_write: list[dict] = []
            next_populations: dict[str, list[Individual]] = {}

            for condition, favoritism in favoritism_by_condition.items():
                next_population, family_rows, summary = _advance_population(
                    populations[condition],
                    condition=condition,
                    favoritism=favoritism,
                    generation=generation,
                    master_seed=args.seed,
                    max_ticks=args.max_ticks,
                    grid_w=args.grid_w,
                    grid_h=args.grid_h,
                    num_threats=args.threats,
                    food_start=args.food_start,
                    food_spawn_interval=args.food_spawn_interval,
                    food_spawn_n=args.food_spawn_n,
                    child_hunger_growth=args.child_hunger_growth,
                    child_warmth_decay=args.child_warmth_decay,
                    threat_injury_per_tick=args.threat_injury_per_tick,
                    mutation_sigma=args.mutation_sigma,
                )
                overflow = len(next_population) > args.max_population
                summary["safety_limit_hit"] = int(overflow)
                rows_to_write.extend(family_rows)
                rows_to_write.append(summary)
                next_populations[condition] = next_population
                print(
                    f"Generation {generation + 1}/{args.generations} "
                    f"{condition}: {len(populations[condition])} mothers, "
                    f"{len(next_population)} surviving offspring"
                )
                safety_stop = safety_stop or overflow

            writer.writerows(rows_to_write)
            output_file.flush()
            os.fsync(output_file.fileno())

            if safety_stop:
                print(
                    f"Safety stop after generation {generation + 1}: a condition "
                    f"would exceed {args.max_population} mothers in the next "
                    "generation. No survivors were culled; completed data is saved."
                )
                break

            populations = next_populations
            if not any(populations.values()):
                print(
                    f"Both populations went extinct after generation {generation + 1}."
                )
                break

    print(f"Wrote {csv_path}")
    print(f"Wrote {config_path}")
    print(
        "Create the comparison graph with: "
        f"{sys.executable} plot_favoritism_lineages.py {csv_path}"
    )


if __name__ == "__main__":
    main()
