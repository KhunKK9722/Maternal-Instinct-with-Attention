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


# Tick-log data categories (for --tick-log-categories)
TICK_LOG_CATEGORIES = {
    "physiological": ("energy", "fatigue"),
    "psychological": ("bonding", "fear_threat", "stress", "closeness_child"),
    "hormones": ("oxytocin", "cortisol"),
    "motivations": ("mot_forage", "mot_care", "mot_self", "mot_protect"),
    "selected_motivation": ("sel_forage", "sel_care", "sel_self", "sel_protect"),
    "weights_u": ("u_fixed", "u_plastic"),
    "weights_w": ("w_fixed", "w_plastic"),
    "child_states": ("hunger", "warmth", "injury"),
}

ALL_TICK_LOG_CATEGORIES = tuple(TICK_LOG_CATEGORIES.keys())
DEFAULT_TICK_LOG_CATEGORIES = ALL_TICK_LOG_CATEGORIES


def _node_id_leftmost(generation: int) -> int:
    """Node ID for leftmost path (always child 0)."""
    return (1 << generation) - 1


def _node_id_rightmost(generation: int) -> int:
    """Node ID for rightmost path (always child 1)."""
    return (1 << (generation + 1)) - 2


def _write_tick_log(world: World, path: str, categories: set[str]) -> None:
    """Write per-tick history from a World to CSV (compatible with plot_logged_run.py)."""
    # Build rows from history deques
    rows = []
    max_len = len(world.tick_history)
    if max_len == 0:
        return

    mother_ids = list(world.mother_history.keys())
    child_ids = list(world.child_history.keys())

    # Determine which categories to include
    include_physiological = "physiological" in categories
    include_psychological = "psychological" in categories
    include_hormones = "hormones" in categories
    include_motivations = "motivations" in categories
    include_selected_motivation = "selected_motivation" in categories
    include_weights_u = "weights_u" in categories
    include_weights_w = "weights_w" in categories
    include_child_states = "child_states" in categories

    for i in range(max_len):
        tick = world.tick_history[i]
        row = {"tick": tick}

        # Mother states (m0_, m1_, ...)
        for mi, mid in enumerate(mother_ids):
            hist = world.mother_history[mid]
            prefix = f"m{mi}_"

            if include_physiological:
                for key in ("energy", "fatigue"):
                    if key in hist and i < len(hist[key]):
                        row[f"{prefix}{key}"] = hist[key][i]

            if include_psychological:
                for key in ("bonding", "fear_threat", "stress", "closeness_child"):
                    if key in hist and i < len(hist[key]):
                        row[f"{prefix}{key}"] = hist[key][i]

            if include_hormones:
                if "oxytocin" in hist and i < len(hist["oxytocin"]):
                    row[f"{prefix}OT"] = hist["oxytocin"][i]
                if "cortisol" in hist and i < len(hist["cortisol"]):
                    row[f"{prefix}CORT"] = hist["cortisol"][i]

            if include_motivations:
                for mot in ("Forage", "Care", "Self", "Protect"):
                    key = f"mot_{mot.lower()}"
                    if key in hist and i < len(hist[key]):
                        row[f"{prefix}mot_{mot}"] = hist[key][i]

            if include_selected_motivation:
                for mot in ("Forage", "Care", "Self", "Protect"):
                    key = f"sel_{mot.lower()}"
                    if key in hist and i < len(hist[key]):
                        row[f"{prefix}sel_{mot}"] = hist[key][i]

            if include_weights_u:
                for wtype in ("u_fixed", "u_plastic"):
                    for cat in ("forage", "care", "self", "protect"):
                        for subkey in ("child_hunger", "energy_deficit", "low_fear",
                                       "child_warmth", "closeness_deficit", "bonding",
                                       "fatigue", "fear", "stress",
                                       "child_injury", "fear", "closeness_deficit", "bonding"):
                            hkey = f"{wtype}_{cat}_{subkey}"
                            if hkey in hist and i < len(hist[hkey]):
                                row[f"{prefix}{hkey}"] = hist[hkey][i]

            if include_weights_w:
                for wtype in ("w_fixed", "w_plastic"):
                    for cat in ("forage", "care", "self", "protect", "child_need"):
                        for subkey in ("child_hunger", "energy_deficit", "low_fear",
                                       "child_warmth", "closeness_deficit", "bonding",
                                       "fatigue", "fear", "stress"):
                            hkey = f"{wtype}_{cat}_{subkey}"
                            if hkey in hist and i < len(hist[hkey]):
                                row[f"{prefix}{hkey}"] = hist[hkey][i]

        # Child states (c0_, c1_, ...)
        if include_child_states:
            for ci, cid in enumerate(child_ids):
                hist = world.child_history[cid]
                prefix = f"c{ci}_"
                for key in ("hunger", "warmth", "injury"):
                    if key in hist and i < len(hist[key]):
                        row[f"{prefix}{key}"] = hist[key][i]

        rows.append(row)

    # Write CSV
    if not rows:
        return
    fieldnames = sorted(set().union(*(r.keys() for r in rows)))
    # Ensure tick is first
    fieldnames.remove("tick")
    fieldnames = ["tick"] + fieldnames

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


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
    return_world: bool = False,
) -> tuple[dict, list[bool], World | None]:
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
        "favoritism": world.favoritism,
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
    return record, child_survived, world


def _advance_population(
    population: list[Individual],
    *,
    condition: str,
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
    log_ticks_node_ids: set[int] | None = None,
    track_only_extremes: bool = True,
) -> tuple[list[Individual], list[dict], dict, dict[int, World]]:
    """
    If track_only_extremes=True, only propagate the leftmost (always child 0)
    and rightmost (always child 1) lineages. All middle branches are discarded.
    """
    next_population: list[Individual] = []
    family_rows: list[dict] = []
    logged_worlds: dict[int, World] = {}

    # Determine which node_ids to evaluate this generation
    if track_only_extremes:
        if generation == 0:
            # Generation 0: only root exists, evaluate it
            target_node_ids = {0}
        else:
            # Leftmost path: always child 0 -> node_id = (1 << gen) - 1
            # Rightmost path: always child 1 -> node_id = (1 << (gen + 1)) - 2
            target_node_ids = {
                _node_id_leftmost(generation),
                _node_id_rightmost(generation),
            }
        # Filter population to only those we're tracking
        individuals_to_eval = [ind for ind in population if ind.node_id in target_node_ids]
    else:
        individuals_to_eval = sorted(population, key=lambda member: member.node_id)

    for individual in individuals_to_eval:
        episode_seed = _derived_seed(
            master_seed, generation, individual.node_id
        )
        return_world = log_ticks_node_ids is not None and individual.node_id in log_ticks_node_ids
        row, children_survived, world = _run_family(
            individual,
            condition=condition,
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
            return_world=return_world,
        )
        if return_world and world is not None:
            logged_worlds[individual.node_id] = world

        offspring_count = 0
        # Only create offspring for the extreme paths
        if track_only_extremes:
            if generation == 0:
                # Root produces BOTH children to start the two lines
                child_indices = [0, 1]
            else:
                # Leftmost parent -> only child 0 survives to continue leftmost line
                # Rightmost parent -> only child 1 survives to continue rightmost line
                target_child_index = 0 if individual.node_id == _node_id_leftmost(generation) else 1
                child_indices = [target_child_index]
        else:
            child_indices = [0, 1]

        for child_index in child_indices:
            survived = children_survived[child_index]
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
        "favoritism": family_rows[0]["favoritism"] if family_rows else 0.0,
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
    return next_population, family_rows, summary, logged_worlds


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run a single branching maternal-behavior lineage. "
            "Favoritism is controlled by World class default (core/world.py)."
        )
    )
    parser.add_argument("--generations", type=int, default=DEFAULT_GENERATIONS)
    parser.add_argument(
        "--max-population",
        type=int,
        default=DEFAULT_MAX_POPULATION,
        help="Safety ceiling; stop and save rather than cull survivors.",
    )
    parser.add_argument("--ticks", type=int, default=DEFAULT_MAX_TICKS, help="Max ticks per episode (default 1000)")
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
    parser.add_argument(
        "--log",
        action="store_true",
        help="Write per-tick history to <output_dir>/tick_log_<PATH>_gen<G>.csv "
        "compatible with plot_logged_run.py",
    )
    parser.add_argument(
        "--tick-log-paths",
        nargs="+",
        choices=["leftmost", "rightmost", "both"],
        default=["leftmost", "rightmost"],
        help="Which lineage path(s) to log per-tick data for (default: leftmost rightmost). "
        "Leftmost = always child 0 (C0); rightmost = always child 1 (C1).",
    )
    parser.add_argument(
        "--tick-log-generations",
        type=str,
        default="0",
        help="Which generations to log: 'all', 'last', or comma-separated list (e.g. '0,4,9'). Default: 0",
    )
    parser.add_argument(
        "--tick-log-categories",
        nargs="+",
        choices=ALL_TICK_LOG_CATEGORIES,
        default=DEFAULT_TICK_LOG_CATEGORIES,
        help="Data categories to include in tick logs. "
        f"Default: {', '.join(DEFAULT_TICK_LOG_CATEGORIES)}",
    )
    parser.add_argument(
        "--tick-log-include-weights",
        action="store_true",
        help="Include weight trajectories (u_fixed/u_plastic, w_fixed/w_plastic) in tick logs. "
        "Equivalent to adding 'weights_u weights_w' to --tick-log-categories.",
    )
    parser.add_argument(
        "--full-branching",
        action="store_true",
        help="Track all surviving offspring (full branching). Default: only leftmost/rightmost extremes.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output directory without prompting.",
    )
    args = parser.parse_args()

    if args.generations < 1:
        parser.error("--generations must be at least 1")
    if args.max_population < 1:
        parser.error("--max-population must be at least 1")
    if args.ticks < 1:
        parser.error("--ticks must be at least 1")
    if not 0.0 <= args.mutation_sigma:
        parser.error("--mutation-sigma must be >= 0")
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
    if not args.force and (os.path.exists(csv_path) or os.path.exists(config_path)):
        parser.error(
            f"output already exists in {output_dir}; choose a new --output-dir "
            "or use --force to overwrite"
        )
    # Remove existing files if force
    if args.force:
        for p in (csv_path, config_path):
            if os.path.exists(p):
                os.remove(p)

    config = vars(args).copy()
    config["condition"] = "favoritism"
    config["population_limit_scope"] = "single"
    with open(config_path, "x", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)
        config_file.write("\n")

    # Parse tick-log generations
    if args.tick_log_generations == "all":
        log_generations = set(range(args.generations))
    elif args.tick_log_generations == "last":
        log_generations = {args.generations - 1} if args.generations > 0 else set()
    else:
        try:
            log_generations = {int(g.strip()) for g in args.tick_log_generations.split(",")}
        except ValueError:
            parser.error("--tick-log-generations must be 'all', 'last', or comma-separated integers")

    # Parse tick-log paths
    log_paths = args.tick_log_paths
    if "both" in log_paths:
        log_paths = ["leftmost", "rightmost"]

    # Combine categories
    categories = set(args.tick_log_categories)
    if args.tick_log_include_weights:
        categories.update(["weights_u", "weights_w"])

    population = [Individual(0, baseline_zero_motivation_genome())]
    safety_stop = False

    with open(csv_path, "x", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        output_file.flush()
        os.fsync(output_file.fileno())

        for generation in range(args.generations):
            rows_to_write: list[dict] = []

            # Determine which node_ids to log for this generation
            log_node_ids = set()
            if args.log and generation in log_generations:
                for path in log_paths:
                    if path == "leftmost":
                        log_node_ids.add(_node_id_leftmost(generation))
                    elif path == "rightmost":
                        log_node_ids.add(_node_id_rightmost(generation))

            next_population, family_rows, summary, logged_worlds = _advance_population(
                population,
                condition="favoritism",
                generation=generation,
                master_seed=args.seed,
                max_ticks=args.ticks,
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
                log_ticks_node_ids=log_node_ids,
                track_only_extremes=not args.full_branching,
            )
            overflow = len(next_population) > args.max_population
            summary["safety_limit_hit"] = int(overflow)
            rows_to_write.extend(family_rows)
            rows_to_write.append(summary)
            print(
                f"Generation {generation + 1}/{args.generations}: "
                f"{len(population)} mothers, {len(next_population)} surviving offspring"
            )
            safety_stop = safety_stop or overflow

            writer.writerows(rows_to_write)
            output_file.flush()
            os.fsync(output_file.fileno())

            if args.log and logged_worlds:
                for node_id, world in logged_worlds.items():
                    path_label = "leftmost" if node_id == _node_id_leftmost(generation) else "rightmost"
                    tick_log_path = os.path.join(output_dir, f"tick_log_{path_label}_gen{generation}.csv")
                    _write_tick_log(world, tick_log_path, categories)
                    print(f"  Wrote per-tick log: {tick_log_path}")

            if safety_stop:
                print(
                    f"Safety stop after generation {generation + 1}: "
                    f"would exceed {args.max_population} mothers in the next "
                    "generation. No survivors were culled; completed data is saved."
                )
                break

            population = next_population
            if not population:
                print(
                    f"Population went extinct after generation {generation + 1}."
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
