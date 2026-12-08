"""
Mother agent decision-making policy.

Pipeline per tick:
1. Compute motivation scores (Forage, Care, Self, Protect)
2. Select dominant motivation (argmax)
3. Choose goal position + immediate action from motivation
4. Pathfind toward goal (A* or greedy fallback)
5. Apply actions (feed, care, eat, rest, protect)
6. Update outcome-gated plasticity (learn from results)
"""

import numpy as np
from func.path_finding import astar
from core.agents import (
    ACTION_COST,
    BASAL_METABOLIC_COST,
    MOVE_COST,
    weighted_sum,
)
from core.sim.movement import in_bounds, best_step
from core.policies.deficit import IDEAL_VALUE, deficit_abs, deficit_high, deficit_low


# ─── Helpers ────────────────────────────────────────────────────────────

THREAT_WARNING_RADIUS = 8.0
MOTHER_ENERGY_RESERVE_TICKS = 20.0


def maternal_energy_deadline(mother):
    """Conservatively estimate ticks until energy depletion while moving."""
    move_cost = abs(BASAL_METABOLIC_COST) + abs(MOVE_COST["energy"])
    action_cost = abs(BASAL_METABOLIC_COST) + abs(ACTION_COST["energy"])
    worst_case_loss = max(move_cost, action_cost)
    return mother.energy / worst_case_loss if worst_case_loss > 0 else float("inf")


def should_prioritize_maternal_foraging(mother, food_perceived, world, child_deadline):
    """Prioritize eating before the mother runs out of energy or food access."""
    if mother.food_inventory > 0:
        food_recovery_ticks = 1.0
    elif food_perceived:
        food_recovery_ticks = min(distance for _, distance in food_perceived) + 1.0
    else:
        spawn_interval = getattr(world, "food_spawn_interval", None)
        if not spawn_interval or getattr(world, "food_spawn_n", 0) <= 0:
            return False
        food_recovery_ticks = (
            spawn_interval + max(world.grid_w, world.grid_h) + 1.0
        )

    return (
        maternal_energy_deadline(mother)
        <= food_recovery_ticks + MOTHER_ENERGY_RESERVE_TICKS
        and maternal_energy_deadline(mother) < child_deadline
    )


def food_at_cell(world, x, y):
    """Return the first uncollected food at (x, y), or None."""
    for food in world.foods:
        if not food.collected and (food.x, food.y) == (x, y):
            return food
    return None


def clamp(value, lo=0.0, hi=100.0):
    """Clamp a value to [lo, hi]."""
    return max(lo, min(value, hi))


def child_urgency(mother, child, world):
    """Return a 0..1+ care priority derived from one child's current risk."""
    hunger = deficit_high(child.hunger, IDEAL_VALUE["C_hunger"]) / 100.0
    warmth = deficit_abs(child.warmth, IDEAL_VALUE["C_warmth"]) * 2.0 / 100.0
    injury = deficit_high(child.injury, IDEAL_VALUE["C_injury"]) / 100.0
    threat_risk = 0.0
    for threat in world.threats:
        distance = child.distance_to(threat.x, threat.y, metric="octile")
        threat_risk = max(threat_risk, max(0.0, (10.0 - distance) / 10.0))
    return 0.35 * hunger + 0.30 * warmth + 0.25 * injury + 0.10 * threat_risk


def child_failure_deadlines(child, threat_injury_per_tick=4.0, world=None):
    """Estimate deadlines for unmet needs, threat contact, and injury."""
    hunger_rate = getattr(child, "hunger_increase_rate", 0.5)
    hunger_deadline = (
        (100.0 - child.hunger) / hunger_rate if hunger_rate > 0 else float("inf")
    )
    warmth_rate = child.warmth_decay_rate
    warmth_deadline = (
        child.warmth / warmth_rate if warmth_rate > 0 else float("inf")
    )
    injury_deadline = float("inf")
    mother = child.mother
    shielded = (
        mother is not None
        and mother.is_alive()
        and child.distance_to(mother.x, mother.y, metric="octile") <= 1.5
    )
    if threat_injury_per_tick > 0 and (
        child.injury >= 80.0 or (child.threat_close and not shielded)
    ):
        injury_deadline = (100.0 - child.injury) / threat_injury_per_tick
    threat_distances = [
        child.distance_to(threat.x, threat.y, metric="octile")
        for threat in getattr(world, "threats", [])
        if threat.mode == "chase"
    ]
    threat_distance = min(threat_distances, default=float("inf"))
    threat_deadline = (
        max(0.0, threat_distance - 1.5)
        if threat_distance <= THREAT_WARNING_RADIUS and not shielded
        else float("inf")
    )
    return {
        "Forage": max(0.0, hunger_deadline),
        "Care": max(0.0, warmth_deadline),
        "Protect": max(0.0, min(injury_deadline, threat_deadline)),
    }


def child_is_emergency(child, threat_injury_per_tick=4.0, world=None):
    """True when a child's nearest survival deadline is within 50 ticks."""
    return min(
        child_failure_deadlines(child, threat_injury_per_tick, world).values()
    ) <= 50.0


def select_target_child(mother, world):
    """Choose the child to receive the mother's next child-directed action.

    Ordinary choices are sampled in proportion to urgency times affinity, so
    affinity is a preference rather than an argmax threshold. Emergency choices
    use the nearest survival deadline and ignore favoritism.
    """
    children = mother.living_children()
    if not children:
        mother._child_target_pending = False
        return None

    injury_rate = getattr(world, "threat_injury_per_tick", 4.0)
    deadlines = {
        child: child_failure_deadlines(child, injury_rate, world)
        for child in children
    }
    emergencies = [
        child for child in children if min(deadlines[child].values()) <= 50.0
    ]

    def completed_actions(child):
        return sum(
            mother.child_action_counts[action].get(child.id, 0)
            for action in ("care", "feed")
        )

    if emergencies:
        best_deadline = min(min(deadlines[child].values()) for child in emergencies)
        tied = [
            child
            for child in emergencies
            if np.isclose(
                min(deadlines[child].values()),
                best_deadline,
                rtol=0.0,
                atol=1e-12,
            )
        ]
        least_served_count = min(completed_actions(child) for child in tied)
        least_served = [
            child
            for child in tied
            if completed_actions(child) == least_served_count
        ]
        if mother.target_child in least_served:
            target = mother.target_child
        else:
            cursor = mother._child_tie_cursor
            mother._child_tie_cursor += 1
            target = least_served[cursor % len(least_served)]
    else:
        if mother._child_target_pending and mother.target_child in children:
            if (
                completed_actions(mother.target_child)
                == mother._child_target_action_count
            ):
                return mother.target_child
            mother._child_target_pending = False

        weights = [
            child_urgency(mother, child, world) * mother.child_affinity(child)
            for child in children
        ]
        if sum(weights) <= 0.0:
            weights = [mother.child_affinity(child) for child in children]
        if sum(weights) <= 0.0:
            weights = [1.0] * len(children)
        probabilities = np.asarray(weights, dtype=float)
        probabilities /= probabilities.sum()
        target = children[int(np.random.choice(len(children), p=probabilities))]

    mother._child_target_pending = True
    mother._child_target_action_count = completed_actions(target)
    return target


# ═══════════════════════════════════════════════════════════════════════
# STEP 1 — Proposal Generation (movement + action intent)
# ═══════════════════════════════════════════════════════════════════════

def mother_policy_propose(world):
    """
    For each mother, compute motivation → choose goal → plan path.

    Returns
    -------
    proposals : dict {mother: (target_x, target_y)}
    intents   : dict with 'prev_pos', 'forage_modes', 'intended_actions'
    """
    perception_range = 8  # Bounded perception: ~8 cell octile distance (realistic search)
    proposals = {}
    occupied_now = {(m.x, m.y) for m in world.mothers}
    all_visible_entities = world.foods + world.mothers + world.children + world.threats

    forage_modes = {}
    intended_actions = {}
    prev_positions = {mother: (mother.x, mother.y) for mother in world.mothers}

    for mother in world.mothers:
        # Passive survival lower bound: freeze mothers (no move, no action).
        if getattr(world, "passive_mothers", False):
            proposals[mother] = (mother.x, mother.y)
            continue

        food_perceived, _ = mother.scan_perception(
            all_visible_entities, perception_range=perception_range
        )

        # --- Select child target, then motivation ---
        mother.target_child = select_target_child(mother, world)
        compute_motivations(mother)
        mother.selected_motivation = select_motivation(mother)
        injury_rate = getattr(world, "threat_injury_per_tick", 4.0)
        child_deadline = (
            min(child_failure_deadlines(mother.target_child, injury_rate, world).values())
            if mother.target_child is not None
            else float("inf")
        )
        maternal_energy_emergency = should_prioritize_maternal_foraging(
            mother, food_perceived, world, child_deadline
        )
        emergency_motivation = select_emergency_motivation(
            mother.target_child,
            injury_rate,
            world,
        )
        if maternal_energy_emergency:
            mother.selected_motivation = "Forage"
        elif emergency_motivation is not None:
            mother.selected_motivation = emergency_motivation

        # Segment-based credit assignment (optional):
        # update when motivation changes (or every K ticks if capped).
        _plasticity_segment_on_select(mother, world)

        # Store deficit at the moment of selection for outcome-gated plasticity.
        # This is intentionally after selection so "local" deficit can align to the chosen motivation.
        deficit_signal = getattr(world, "plasticity_deficit_signal", "global")
        if deficit_signal == "local":
            mother._deficit_before = compute_local_deficit(mother, mother.selected_motivation)
        else:
            mother._deficit_before = compute_overall_deficit(mother)
        goal, action, forage_mode = choose_goal_from_motivation(
            world,
            mother,
            mother.selected_motivation,
            food_perceived,
            prioritize_self_foraging=maternal_energy_emergency,
        )


        # If an immediate action was chosen (no movement needed)
        if action is not None:
            intended_actions[mother] = action
            proposals[mother] = (mother.x, mother.y)
            if forage_mode is not None:
                forage_modes[mother] = forage_mode
            continue

        if forage_mode is not None:
            forage_modes[mother] = forage_mode

        # No goal → stay put
        if goal is None:
            proposals[mother] = (mother.x, mother.y)
            continue

        # Already at goal → stay
        if goal == (mother.x, mother.y):
            proposals[mother] = (mother.x, mother.y)
            continue

        # --- Pathfinding ---
        blocked = {(m.x, m.y) for m in world.mothers if m is not mother}
        blocked |= {(c.x, c.y) for c in world.children
                    if (c is not mother.target_child) and (not c.is_carried)}
        blocked |= {(t.x, t.y) for t in world.threats}

        path = astar(
            (mother.x, mother.y), goal,
            world.grid_w, world.grid_h, blocked, moves_8=True
        )

        if path is None:
            next_x, next_y = best_step(
                mother, goal, occupied_now,
                world.grid_w, world.grid_h, world.RANDOM_MOVES
            )
        elif len(path) < 2:
            next_x, next_y = mother.x, mother.y
        else:
            next_x, next_y = path[1]
            if (next_x, next_y) in occupied_now and (next_x, next_y) != (mother.x, mother.y):
                next_x, next_y = best_step(
                    mother, goal, occupied_now,
                    world.grid_w, world.grid_h, world.RANDOM_MOVES
                )

        proposals[mother] = (next_x, next_y)

    intents = {
        "prev_pos": prev_positions,
        "forage_modes": forage_modes,
        "intended_actions": intended_actions,
    }
    return proposals, intents


# ═══════════════════════════════════════════════════════════════════════
# STEP 2 — Apply Actions
# ═══════════════════════════════════════════════════════════════════════

def apply_mother_intents(world, intents):
    """Apply all mother actions (move costs, child drop, feed, care, etc.)."""
    prev_positions = intents["prev_pos"]
    actions = intents["intended_actions"]

    # Expose action executed this tick for external logging/analysis.
    for mother in world.mothers:
        mother._last_action = actions.get(mother) if actions.get(mother) is not None else "none"

    # --- Update physiology (energy/fatigue costs) ---
    for mother in world.mothers:
        moved = (prev_positions[mother] != (mother.x, mother.y))
        action = actions.get(mother)
        acted = action is not None and action != "rest"
        rested = (action == "rest")
        mother.update_physiology(moved=moved, acted=acted, rested=rested)

    # --- Drop any carried child if mother moved ---
    for mother in world.mothers:
        moved = prev_positions[mother] != (mother.x, mother.y)
        if moved:
            for child in mother.children:
                if child.is_carried:
                    child.set_carried(False)
                    mother.picking_child(False)
                    child.x, child.y = prev_positions[mother]

    # --- Execute actions ---
    for mother in world.mothers:
        action = actions.get(mother)
        child = mother.target_child

        if action == "care":
            if child and (mother.x, mother.y) == (child.x, child.y):
                # Config: +5 warmth per care action
                child.warmth = min(50.0, child.warmth + 5.0)
                mother.child_action_counts["care"][child.id] += 1

        elif action == "rest":
            pass  # Mother rests (no action needed, physiology handles recovery)

        elif action == "eat":
            if mother.food_inventory > 0:
                mother.food_inventory -= 1
                energy_before = mother.energy
                mother.energy = min(100, mother.energy + 10)
                mother.food_eaten_count += 1
                mother.food_energy_gained += mother.energy - energy_before
            else:
                food = food_at_cell(world, mother.x, mother.y)
                if food is not None:
                    food.collect()
                    energy_before = mother.energy
                    mother.energy = min(100, mother.energy + 10)
                    mother.food_eaten_count += 1
                    mother.food_energy_gained += mother.energy - energy_before

        elif action == "pick_food":
            food = food_at_cell(world, mother.x, mother.y)
            if food and not food.collected:
                food.collect()
                mother.food_inventory += 1
                mother.food_collected_count += 1

        elif action == "feed_child":
            if (child and child.is_alive()
                    and mother.food_inventory > 0
                    and (mother.x, mother.y) == (child.x, child.y)):
                mother.food_inventory -= 1
                # Config: -10 hunger per feed action
                child.hunger = max(0, child.hunger - 10)
                mother.child_action_counts["feed"][child.id] += 1

        elif action == "threaten":
            pass  # Placeholder for future threat confrontation mechanics

    # --- Step 6: plasticity update (optional, controlled by world.plasticity_rule) ---
    plasticity_rule = getattr(world, "plasticity_rule", None)
    if plasticity_rule is None:
        return
    if plasticity_rule not in ("outcome", "outcome_adaptive", "outcome_signed", "outcome_adaptive_signed"):
        raise NotImplementedError(f"Unsupported plasticity_rule on baseline: {plasticity_rule!r}")
    for mother in world.mothers:
        update_plasticity(mother, actions.get(mother), world)


# ═══════════════════════════════════════════════════════════════════════
# Motivation Computation
# ═══════════════════════════════════════════════════════════════════════

def compute_motivations(mother):
    """
    Compute all four motivation scores for a mother based on her
    current states and her selected target child's needs.

    Motivations:
    - Forage:  driven by child hunger, own energy deficit, low fear
    - Care:    driven by child warmth deficit, closeness deficit, bonding
    - Self:    driven by fatigue, fear, stress
    - Protect: driven by child injury, fear, closeness deficit, bonding
    """
    normalize = 100.0
    mw = mother.motivation_weights  # shorthand

    # --- Compute mother-side signals (normalized to [0, 1]) ---
    closeness_deficit = deficit_abs(mother.closeness_child, IDEAL_VALUE['M_closeness']) / normalize
    energy_deficit = deficit_low(mother.energy, IDEAL_VALUE['M_energy']) / normalize
    fear = mother.fear_threat / normalize
    bonding = mother.bonding / normalize
    fatigue = mother.fatigue / normalize
    stress = mother.stress / normalize

    # --- Compute child-side signals ---
    if mother.target_child is not None and mother.target_child.alive:
        child = mother.target_child
        child_hunger = deficit_high(child.hunger, IDEAL_VALUE['C_hunger']) / normalize
        child_warmth = deficit_abs(child.warmth, IDEAL_VALUE['C_warmth']) * 2 / normalize  # range [0,50]
        child_injury = deficit_high(child.injury, IDEAL_VALUE['C_injury']) / normalize
    else:
        child_hunger = 0.0
        child_warmth = 0.0
        child_injury = 0.0
        closeness_deficit = 0.0

    # --- Forage motivation ---
    forage_sum = weighted_sum(mw["forage"], ['child_hunger', 'energy_deficit', 'low_fear'])
    motivation_forage = 100.0 * (
        mw["forage"]["child_hunger"] * child_hunger +
        mw["forage"]["energy_deficit"] * energy_deficit +
        mw["forage"]["low_fear"] * (1.0 - fear) # This makes the forage bias when the mother is not scared but also need to keep for the future adjust 
    ) / forage_sum

    # --- Care motivation ---
    care_sum = weighted_sum(mw["care"], ['child_warmth', 'closeness_deficit', 'bonding'])
    motivation_care = 100.0 * (
        mw["care"]["child_warmth"] * child_warmth +
        mw["care"]["closeness_deficit"] * closeness_deficit +
        mw["care"]["bonding"] * bonding
    ) / care_sum

    # --- Self motivation ---
    self_sum = weighted_sum(mw["self"], ['fatigue', 'fear', 'stress'])
    motivation_self = 100.0 * (
        mw["self"]["fatigue"] * fatigue +
        mw["self"]["fear"] * fear +
        mw["self"]["stress"] * stress
    ) / self_sum

    # --- Protect motivation ---
    protect_sum = weighted_sum(mw["protect"], ['child_injury', 'fear', 'closeness_deficit', 'bonding'])
    motivation_protect = 100.0 * (
        mw["protect"]["child_injury"] * child_injury +
        mw["protect"]["fear"] * fear +
        mw["protect"]["closeness_deficit"] * closeness_deficit +
        mw["protect"]["bonding"] * bonding
    ) / protect_sum

    # --- Store results ---
    mother.motivations['Forage'] = clamp(motivation_forage)
    mother.motivations['Care'] = clamp(motivation_care)
    mother.motivations['Self'] = clamp(motivation_self)
    mother.motivations['Protect'] = clamp(motivation_protect)

    # --- Store inputs for plasticity learning (used after action) ---
    mother._last_motivation_inputs = {
        "forage":  {"child_hunger": child_hunger, "energy_deficit": energy_deficit, "low_fear": 1.0 - fear},
        "care":    {"child_warmth": child_warmth, "closeness_deficit": closeness_deficit, "bonding": bonding},
        "self":    {"fatigue": fatigue, "fear": fear, "stress": stress},
        "protect": {"child_injury": child_injury, "fear": fear, "closeness_deficit": closeness_deficit, "bonding": bonding},
    }
    # Note: deficit_before is stored after motivation selection in mother_policy_propose()


def select_motivation(mother):
    """Select the highest-scoring motivation as the dominant one."""
    motivation_names = list(mother.motivations.keys())
    motivation_values = list(mother.motivations.values())
    best_value = max(motivation_values)
    tied = [
        name
        for name, value in zip(motivation_names, motivation_values)
        if np.isclose(value, best_value, rtol=0.0, atol=1e-12)
    ]
    if len(tied) == 1:
        return tied[0]

    if mother.selected_motivation in tied:
        return mother.selected_motivation

    cursor = mother._motivation_tie_cursor
    mother._motivation_tie_cursor += 1
    return tied[cursor % len(tied)]


def select_emergency_motivation(child, threat_injury_per_tick=4.0, world=None):
    """Choose the action for the child's most urgent survival need."""
    if child is None or not child.is_alive():
        return None
    deadlines = child_failure_deadlines(child, threat_injury_per_tick, world)
    motivation, deadline = min(deadlines.items(), key=lambda item: item[1])
    return motivation if deadline <= 50.0 else None


# ═══════════════════════════════════════════════════════════════════════
# Goal Selection from Motivation
# ═══════════════════════════════════════════════════════════════════════

def choose_goal_from_motivation(
    world,
    mother,
    selected_motivation,
    food_perceived,
    prioritize_self_foraging=False,
):
    """
    Given the selected motivation, determine:
    - goal: (x, y) position to move toward
    - action: immediate action to perform (or None)
    - forage_mode: sub-mode for forage motivation (or None)
    """
    child = mother.target_child

    if selected_motivation == "Forage":
        return _goal_forage(
            world,
            mother,
            child,
            food_perceived,
            prioritize_self=prioritize_self_foraging,
        )

    elif selected_motivation == "Care":
        if child is not None and child.is_alive():
            if (mother.x, mother.y) == (child.x, child.y):
                return (mother.x, mother.y), "care", None
            else:
                return (child.x, child.y), None, None

    elif selected_motivation == "Protect":
        return _goal_protect(world, mother, child)

    elif selected_motivation == "Self":
        return (mother.x, mother.y), "rest", None

    return None, None, None


def _goal_forage(world, mother, child, food_perceived, prioritize_self=False):
    """Determine forage goal: eat self, feed child, or search for food."""
    energy_deficit = deficit_low(mother.energy, IDEAL_VALUE['M_energy'])
    child_hunger = deficit_high(child.hunger, IDEAL_VALUE['C_hunger']) if child else 0

    # Already carrying food → decide who to feed
    if mother.food_inventory > 0:
        if prioritize_self:
            return (mother.x, mother.y), "eat", "eat_self"
        if child and child_hunger > energy_deficit:
            if (mother.x, mother.y) == (child.x, child.y):
                return (mother.x, mother.y), "feed_child", "give_child"
            else:
                return (child.x, child.y), None, "give_child"
        else:
            return (mother.x, mother.y), "eat", "eat_self"

    # Not carrying food → find nearest food
    if food_perceived:
        food_perceived.sort(key=lambda item: item[1])
        target_food = food_perceived[0][0]

        if (mother.x, mother.y) == (target_food.x, target_food.y):
            if prioritize_self:
                return (mother.x, mother.y), "eat", "fetch_for_self"
            if child and child_hunger > energy_deficit:
                return (mother.x, mother.y), "pick_food", "fetch_for_child"
            else:
                return (mother.x, mother.y), "eat", "fetch_for_self"

        return (target_food.x, target_food.y), None, None

    return (mother.x, mother.y), None, None


def _goal_protect(world, mother, child):
    """Reach the child and stay close while a threat is approaching."""
    if child is None or not child.is_alive():
        return (mother.x, mother.y), None, None

    distance_to_child = mother.distance_to(child.x, child.y, metric="octile")

    # First priority: get close to child
    if distance_to_child > 1.5:
        return (child.x, child.y), None, None

    # Staying within shielding distance lets the threat's flee response work
    # without drawing the mother away from the child.
    nearest_threat = None
    best_dist = 999
    for threat in world.threats:
        dist = child.distance_to(threat.x, threat.y)
        if dist < best_dist:
            best_dist = dist
            nearest_threat = threat

    if nearest_threat is not None and best_dist <= THREAT_WARNING_RADIUS:
        return (mother.x, mother.y), None, None

    if nearest_threat is not None:
        return (nearest_threat.x, nearest_threat.y), None, None

    return (mother.x, mother.y), None, None


# ═══════════════════════════════════════════════════════════════════════
# Overall Deficit (for plasticity learning)
# ═══════════════════════════════════════════════════════════════════════

def compute_overall_deficit(mother):
    """
    Compute a scalar overall deficit score (0 = everything ideal).
    Used for outcome-gated plasticity: did the situation improve after acting?
    """
    norm = 100.0

    # Mother deficits
    total = (
        deficit_low(mother.energy, IDEAL_VALUE["M_energy"]) / norm +
        deficit_abs(mother.closeness_child, IDEAL_VALUE["M_closeness"]) / norm +
        deficit_high(mother.fear_threat, IDEAL_VALUE["M_fear"]) / norm +
        deficit_high(mother.stress, IDEAL_VALUE["M_stress"]) / norm +
        deficit_high(mother.fatigue, IDEAL_VALUE["M_fatigue"]) / norm +
        deficit_low(mother.bonding, IDEAL_VALUE["M_bonding"]) / norm
    )

    # Child deficits
    if mother.child is not None and mother.child.is_alive():
        child = mother.child
        total += deficit_high(child.hunger, IDEAL_VALUE["C_hunger"]) / norm
        total += deficit_abs(child.warmth, IDEAL_VALUE["C_warmth"]) * 2 / norm
        total += deficit_high(child.injury, IDEAL_VALUE["C_injury"]) / norm

    return total


def compute_local_deficit(mother, selected_motivation):
    """
    Compute a motivation-aligned (local) deficit for outcome-gated plasticity.

    Rationale: global deficit mixes many drifting states and can be noisy.
    Local deficit focuses the learning signal on the states that the selected
    motivation/action is intended to improve.
    """
    norm = 100.0
    if not selected_motivation:
        return compute_overall_deficit(mother)

    sel = str(selected_motivation).lower()

    # Mother-side components
    energy_def = deficit_low(mother.energy, IDEAL_VALUE["M_energy"]) / norm
    closeness_def = deficit_abs(mother.closeness_child, IDEAL_VALUE["M_closeness"]) / norm
    fear_def = deficit_high(mother.fear_threat, IDEAL_VALUE["M_fear"]) / norm
    stress_def = deficit_high(mother.stress, IDEAL_VALUE["M_stress"]) / norm
    fatigue_def = deficit_high(mother.fatigue, IDEAL_VALUE["M_fatigue"]) / norm
    bonding_def = deficit_low(mother.bonding, IDEAL_VALUE["M_bonding"]) / norm

    # Child-side components (0 if absent/dead)
    child_hunger_def = 0.0
    child_warmth_def = 0.0
    child_injury_def = 0.0
    if mother.child is not None and mother.child.is_alive():
        child = mother.child
        child_hunger_def = deficit_high(child.hunger, IDEAL_VALUE["C_hunger"]) / norm
        child_warmth_def = deficit_abs(child.warmth, IDEAL_VALUE["C_warmth"]) * 2 / norm
        child_injury_def = deficit_high(child.injury, IDEAL_VALUE["C_injury"]) / norm

    # Align to motivation feature sets used in compute_motivations()
    if sel == "forage":
        return child_hunger_def + energy_def + fear_def
    if sel == "care":
        return child_warmth_def + closeness_def + bonding_def
    if sel == "self":
        return fatigue_def + fear_def + stress_def
    if sel == "protect":
        return child_injury_def + fear_def + closeness_def + bonding_def

    return compute_overall_deficit(mother)


# Backwards-compatible alias (used by mother-plasticity experiments)
def overall_deficit(mother):
    return compute_overall_deficit(mother)


# ═══════════════════════════════════════════════════════════════════════
# Outcome-Gated Plasticity (Learning)
# ═══════════════════════════════════════════════════════════════════════

# Which psych weight categories support each motivation
MOTIVATION_TO_PSYCH_CATEGORIES = {
    "forage":  ["child_need", "cortisol"],
    "care":    ["bonding", "oxytocin"],
    "self":    ["stress", "cortisol", "fear"],
    "protect": ["fear", "child_need"],
}


def _clamp_plastic_weight(plastic_dict, category, key, lo=0.0, hi=2.0):
    """Clamp a single plastic weight to [lo, hi]."""
    plastic_dict[category][key] = max(lo, min(hi, plastic_dict[category][key]))


def update_plasticity(mother, action, world):
    """
    Outcome-gated Hebbian learning:
    - If overall deficit DECREASED after acting → strengthen active weights
    - If overall deficit INCREASED after acting → weaken active weights

    Updates both motivation weights (u) and psych weights (w).
    """
    if not hasattr(mother, "motivation_weights_plastic"):
        return

    update_mode = getattr(world, "plasticity_update_mode", "per_tick")
    if update_mode in ("segment", "segment_capped"):
        # Segment-based updates are handled at motivation selection time.
        return

    base_lr = getattr(mother, "learning_rate", 0.02)
    plasticity_rule = getattr(world, "plasticity_rule", "outcome")
    deficit_before = getattr(mother, "_deficit_before", None)
    if deficit_before is None:
        return

    deficit_signal = getattr(world, "plasticity_deficit_signal", "global")
    if deficit_signal == "local":
        deficit_after = compute_local_deficit(mother, mother.selected_motivation)
    else:
        deficit_after = compute_overall_deficit(mother)
    inputs = getattr(mother, "_last_motivation_inputs", None)
    if inputs is None:
        return

    selected = mother.selected_motivation.lower() if mother.selected_motivation else None
    if selected is None or selected not in mother.motivation_weights_plastic:
        return

    state_threshold = 0.25

    # Adaptive Baldwin-style step size:
    # learn more when overall deficit is high; learn less when stable/low deficit.
    # deficit_before is a scalar sum of normalized deficits (typically O(0..few)).
    if plasticity_rule in ("outcome_adaptive", "outcome_adaptive_signed"):
        lr_min = getattr(mother, "learning_rate_min", 0.002)
        lr_max = getattr(mother, "learning_rate_max", 0.05)
        deficit_scale = getattr(mother, "learning_deficit_scale", 2.0)
        # scale in [0,1]
        s = max(0.0, min(1.0, float(deficit_before) / float(deficit_scale)))
        learning_rate = lr_min + (lr_max - lr_min) * s
    else:
        learning_rate = base_lr

    # Expose learning diagnostics for logging/plots
    mother._last_deficit_before = float(deficit_before)
    mother._last_deficit_after = float(deficit_after)
    mother._last_learning_rate_eff = float(learning_rate)
    mother._last_plasticity_rule = plasticity_rule

    # --- Update motivation weights (plastic) ---
    mot_plastic = mother.motivation_weights_plastic
    for key in mot_plastic[selected]:
        input_value = inputs.get(selected, {}).get(key, 0.0)
        if input_value < state_threshold:
            continue
        if deficit_after < deficit_before:
            mot_plastic[selected][key] += learning_rate
        elif deficit_after > deficit_before:
            mot_plastic[selected][key] -= learning_rate
        _clamp_plastic_weight(mot_plastic, selected, key)

    # --- Update psych weights (plastic) ---
    learn_w = bool(getattr(world, "plasticity_learn_w", True))
    if learn_w and hasattr(mother, "psych_weights_plastic"):
        psych_plastic = mother.psych_weights_plastic
        relevant_categories = MOTIVATION_TO_PSYCH_CATEGORIES.get(selected, [])

        improved = deficit_after < deficit_before
        worsened = deficit_after > deficit_before
        signed = plasticity_rule in ("outcome_signed", "outcome_adaptive_signed")

        # States that are "good when high" vs "bad when high"
        GOOD_HIGH_CATEGORIES = {"oxytocin", "bonding"}
        BAD_HIGH_CATEGORIES = {"fear", "cortisol", "stress", "child_need"}

        def _delta_for_psych(category: str, key: str) -> float:
            """
            Signed update:
            - For BAD-high states: on improvement -> decrease gains, increase decays.
            - For GOOD-high states: on improvement -> increase gains, decrease decays.
            Reverse directions on worsening.
            Fallback: old symmetric rule if key is neither gain nor decay, or category unknown.
            """
            if not (improved or worsened):
                return 0.0
            if (category not in GOOD_HIGH_CATEGORIES) and (category not in BAD_HIGH_CATEGORIES):
                # unknown valence: keep the original symmetric behavior
                return learning_rate if improved else -learning_rate

            is_good_high = category in GOOD_HIGH_CATEGORIES
            is_decay = "decay" in key
            is_gain = ("gain" in key) and not is_decay

            if not (is_gain or is_decay):
                # not a gain/decay parameter: use symmetric update
                return learning_rate if improved else -learning_rate

            # desired sign on improvement
            if is_good_high:
                # want state to be higher -> increase gains, decrease decays
                sign = +1.0 if is_gain else -1.0
            else:
                # want state to be lower -> decrease gains, increase decays
                sign = -1.0 if is_gain else +1.0

            if worsened:
                sign *= -1.0
            return sign * learning_rate

        for category in relevant_categories:
            if category not in psych_plastic:
                continue
            for key in psych_plastic[category]:
                if signed:
                    psych_plastic[category][key] += _delta_for_psych(category, key)
                else:
                    if improved:
                        psych_plastic[category][key] += learning_rate
                    elif worsened:
                        psych_plastic[category][key] -= learning_rate
                _clamp_plastic_weight(psych_plastic, category, key)


def _plasticity_deficit_now(mother, world, selected_motivation):
    """Compute deficit using current world plasticity deficit signal setting."""
    deficit_signal = getattr(world, "plasticity_deficit_signal", "global")
    if deficit_signal == "local":
        return compute_local_deficit(mother, selected_motivation)
    return compute_overall_deficit(mother)


def _plasticity_learning_rate_from(deficit_before: float, mother, world) -> float:
    """Compute effective learning rate, matching update_plasticity() behavior."""
    base_lr = getattr(mother, "learning_rate", 0.02)
    plasticity_rule = getattr(world, "plasticity_rule", "outcome")
    if plasticity_rule in ("outcome_adaptive", "outcome_adaptive_signed"):
        lr_min = getattr(mother, "learning_rate_min", 0.002)
        lr_max = getattr(mother, "learning_rate_max", 0.05)
        deficit_scale = getattr(mother, "learning_deficit_scale", 2.0)
        s = max(0.0, min(1.0, float(deficit_before) / float(deficit_scale)))
        return float(lr_min + (lr_max - lr_min) * s)
    return float(base_lr)


def _plasticity_apply_u_update(mother, selected: str, improved: bool, worsened: bool, learning_rate: float, inputs_avg: dict):
    """Apply u (motivation) plasticity update with the same thresholding/clamping."""
    if selected not in getattr(mother, "motivation_weights_plastic", {}):
        return
    state_threshold = 0.25
    mot_plastic = mother.motivation_weights_plastic
    for key in mot_plastic[selected]:
        input_value = float(inputs_avg.get(key, 0.0))
        if input_value < state_threshold:
            continue
        if improved:
            mot_plastic[selected][key] += learning_rate
        elif worsened:
            mot_plastic[selected][key] -= learning_rate
        _clamp_plastic_weight(mot_plastic, selected, key)


def _plasticity_apply_w_update(mother, selected: str, improved: bool, worsened: bool, learning_rate: float, world):
    """Apply w (psych) plasticity update using the existing rule."""
    learn_w = bool(getattr(world, "plasticity_learn_w", True))
    if (not learn_w) or (not hasattr(mother, "psych_weights_plastic")):
        return
    plasticity_rule = getattr(world, "plasticity_rule", "outcome")
    signed = plasticity_rule in ("outcome_signed", "outcome_adaptive_signed")
    psych_plastic = mother.psych_weights_plastic
    relevant_categories = MOTIVATION_TO_PSYCH_CATEGORIES.get(selected, [])

    # States that are "good when high" vs "bad when high"
    GOOD_HIGH_CATEGORIES = {"oxytocin", "bonding"}
    BAD_HIGH_CATEGORIES = {"fear", "cortisol", "stress", "child_need"}

    def _delta_for_psych(category: str, key: str) -> float:
        if not (improved or worsened):
            return 0.0
        if (category not in GOOD_HIGH_CATEGORIES) and (category not in BAD_HIGH_CATEGORIES):
            return learning_rate if improved else -learning_rate

        is_good_high = category in GOOD_HIGH_CATEGORIES
        is_decay = "decay" in key
        is_gain = ("gain" in key) and not is_decay
        if not (is_gain or is_decay):
            return learning_rate if improved else -learning_rate

        if is_good_high:
            sign = +1.0 if is_gain else -1.0
        else:
            sign = -1.0 if is_gain else +1.0
        if worsened:
            sign *= -1.0
        return sign * learning_rate

    for category in relevant_categories:
        if category not in psych_plastic:
            continue
        for key in psych_plastic[category]:
            if signed:
                psych_plastic[category][key] += _delta_for_psych(category, key)
            else:
                if improved:
                    psych_plastic[category][key] += learning_rate
                elif worsened:
                    psych_plastic[category][key] -= learning_rate
            _clamp_plastic_weight(psych_plastic, category, key)


def _plasticity_segment_on_select(mother, world):
    """
    Segment-based credit assignment:
    - 'segment': update weights only when motivation changes
    - 'segment_capped': also update every K ticks if the same motivation persists

    Deficit is evaluated at the *start* of a tick (after internal state updates),
    which avoids blaming a motivation for movement/action costs before it has time to pay off.
    """
    update_mode = getattr(world, "plasticity_update_mode", "per_tick")
    if update_mode not in ("segment", "segment_capped"):
        return
    if getattr(world, "plasticity_rule", None) is None:
        return
    if not hasattr(mother, "motivation_weights_plastic"):
        return

    current = mother.selected_motivation.lower() if mother.selected_motivation else None
    if current is None:
        return

    # Initialize segment state on first call
    if not hasattr(mother, "_plast_seg_mot"):
        mother._plast_seg_mot = current
        mother._plast_seg_deficit0 = _plasticity_deficit_now(mother, world, mother.selected_motivation)
        mother._plast_seg_len = 0
        mother._plast_seg_input_sum = {}
        mother._plast_seg_input_n = 0

    # Accumulate inputs for the current selected motivation (average over segment)
    inputs = getattr(mother, "_last_motivation_inputs", None) or {}
    cur_inputs = inputs.get(current, {}) if isinstance(inputs, dict) else {}
    for k, v in cur_inputs.items():
        mother._plast_seg_input_sum[k] = mother._plast_seg_input_sum.get(k, 0.0) + float(v)
    mother._plast_seg_input_n = int(mother._plast_seg_input_n) + 1
    mother._plast_seg_len = int(getattr(mother, "_plast_seg_len", 0)) + 1

    prev = getattr(mother, "_plast_seg_mot", current)
    kmax = int(getattr(world, "plasticity_segment_kmax", 20))
    do_cap = (update_mode == "segment_capped") and (kmax > 0) and (mother._plast_seg_len >= kmax)
    changed = (current != prev)

    if not (changed or do_cap):
        return

    # Evaluate the segment that just ended (prev), using current deficit as end-of-segment value.
    deficit0 = float(getattr(mother, "_plast_seg_deficit0", _plasticity_deficit_now(mother, world, mother.selected_motivation)))
    deficit1 = float(_plasticity_deficit_now(mother, world, mother.selected_motivation))
    improved = deficit1 < deficit0
    worsened = deficit1 > deficit0
    learning_rate = _plasticity_learning_rate_from(deficit0, mother, world)

    n = max(1, int(getattr(mother, "_plast_seg_input_n", 1)))
    inputs_avg = {k: float(v) / float(n) for k, v in (getattr(mother, "_plast_seg_input_sum", {}) or {}).items()}

    # Apply updates to weights for the segment's motivation (prev)
    _plasticity_apply_u_update(mother, prev, improved, worsened, learning_rate, inputs_avg)
    _plasticity_apply_w_update(mother, prev, improved, worsened, learning_rate, world)

    # Log diagnostics
    mother._last_deficit_before = float(deficit0)
    mother._last_deficit_after = float(deficit1)
    mother._last_learning_rate_eff = float(learning_rate)
    mother._last_plasticity_rule = getattr(world, "plasticity_rule", None)

    # Start a new segment if changed; otherwise reset (cap) with current as new baseline.
    mother._plast_seg_mot = current
    mother._plast_seg_deficit0 = float(deficit1)
    mother._plast_seg_len = 0
    mother._plast_seg_input_sum = {}
    mother._plast_seg_input_n = 0
