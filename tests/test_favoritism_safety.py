import unittest

import numpy as np

from core.policies.mother import (
    _goal_protect,
    apply_mother_intents,
    mother_policy_propose,
    select_emergency_motivation,
    select_target_child,
)
from core.policies.threat import apply_threat_intents
from core.world import World


def make_world(
    mother_start,
    child_starts,
    threat_starts=(),
    threat_injury_per_tick=4.0,
    food_positions=(),
):
    return World(
        grid_w=8,
        grid_h=8,
        mother_starts=[mother_start],
        child_start=child_starts,
        food_positions=list(food_positions),
        threat_starts=list(threat_starts),
        seed=42,
        day_step=100,
        plasticity_rule=None,
        use_fixed_weights=True,
        threat_injury_per_tick=threat_injury_per_tick,
    )


class FavoritismSafetyTests(unittest.TestCase):
    def test_equal_need_allocation_matches_no_bias_and_favoritism_weights(self):
        world = make_world((1, 1), [(2, 1), (1, 2)])
        mother = world.mothers[0]

        def action_share(affinities):
            mother.child_affinities = affinities
            mother._child_target_pending = False
            mother.child_action_counts["care"] = {"C0": 0, "C1": 0}
            mother.child_action_counts["feed"] = {"C0": 0, "C1": 0}
            np.random.seed(1234)

            for _ in range(1000):
                target = select_target_child(mother, world)
                mother.target_child = target
                mother.child_action_counts["care"][target.id] += 1

            counts = mother.child_action_counts["care"]
            return counts["C0"] / (counts["C0"] + counts["C1"])

        self.assertAlmostEqual(action_share({"C0": 1.0, "C1": 1.0}), 0.5, delta=0.05)
        self.assertAlmostEqual(action_share({"C0": 1.4, "C1": 0.6}), 0.7, delta=0.04)

    def test_target_stays_locked_until_a_child_action_completes(self):
        world = make_world((1, 1), [(2, 1), (1, 2)])
        mother = world.mothers[0]

        first_target = select_target_child(mother, world)
        mother.target_child = first_target

        self.assertIs(select_target_child(mother, world), first_target)

    def test_emergency_action_tracks_nearest_failure_deadline(self):
        world = make_world((1, 1), [(2, 1), (1, 2)])
        child = world.children[0]

        child.warmth = 20.0
        self.assertEqual(select_emergency_motivation(child), "Care")

        child.hunger = 85.0
        self.assertEqual(select_emergency_motivation(child), "Forage")

    def test_approaching_threat_triggers_protect_before_contact(self):
        world = make_world((0, 0), [(2, 1), (1, 2)], [(7, 1)])
        world.threats[0].mode = "chase"
        child = world.children[0]

        self.assertEqual(select_emergency_motivation(child, world=world), "Protect")

    def test_fleeing_threat_does_not_keep_mother_in_emergency_protection(self):
        world = make_world((0, 0), [(2, 1), (1, 2)], [(7, 1)])
        world.threats[0].mode = "flee"
        child = world.children[0]

        self.assertIsNone(select_emergency_motivation(child, world=world))

    def test_already_shielded_child_does_not_force_emergency_protection(self):
        world = make_world((2, 2), [(2, 3), (1, 2)], [(5, 3)])
        world.threats[0].mode = "chase"
        child = world.children[0]

        self.assertIsNone(select_emergency_motivation(child, world=world))

    def test_threat_emergency_overrides_a_locked_child_target(self):
        world = make_world((0, 0), [(2, 1), (1, 2)], [(7, 1)])
        world.threats[0].mode = "chase"
        mother = world.mothers[0]
        threatened_child = world.children[0]
        mother.target_child = world.children[1]
        mother._child_target_pending = True
        mother._child_target_action_count = 0

        self.assertIs(select_target_child(mother, world), threatened_child)

    def test_mother_shields_adjacent_child_from_threat_contact(self):
        world = make_world((2, 2), [(2, 3)], [(2, 3)])
        child = world.children[0]
        threat = world.threats[0]

        apply_threat_intents(world, {"target_child": {threat: child}})

        self.assertEqual(child.injury, 0.0)
        self.assertEqual(child.threat_contact_ticks, 0)

    def test_unprotected_threat_contact_still_causes_injury(self):
        world = make_world((0, 0), [(4, 4)], [(4, 4)])
        child = world.children[0]
        threat = world.threats[0]

        apply_threat_intents(world, {"target_child": {threat: child}})

        self.assertEqual(child.injury, 4.0)
        self.assertEqual(child.threat_contact_ticks, 1)

    def test_threat_contact_damage_uses_world_configuration(self):
        world = make_world((0, 0), [(4, 4)], [(4, 4)], threat_injury_per_tick=1.5)
        child = world.children[0]
        threat = world.threats[0]

        apply_threat_intents(world, {"target_child": {threat: child}})

        self.assertEqual(child.injury, 1.5)
        self.assertEqual(child.threat_contact_ticks, 1)

    def test_low_energy_mother_prioritizes_eating_over_child_deadline(self):
        world = make_world((1, 1), [(2, 1), (1, 2)])
        mother = world.mothers[0]
        mother.energy = 5.0
        mother.food_inventory = 1

        _, intents = mother_policy_propose(world)

        self.assertEqual(mother.selected_motivation, "Forage")
        self.assertEqual(intents["intended_actions"][mother], "eat")
        apply_mother_intents(world, intents)
        self.assertEqual(mother.food_eaten_count, 1)
        self.assertEqual(mother.food_inventory, 0)
        self.assertGreater(mother.food_energy_gained, 0.0)

    def test_food_collection_and_self_eating_are_counted(self):
        world = make_world(
            (1, 1),
            [(2, 1), (1, 2)],
            food_positions=[(1, 1)],
        )
        mother = world.mothers[0]

        intents = {
            "prev_pos": {mother: (mother.x, mother.y)},
            "intended_actions": {mother: "pick_food"},
        }
        apply_mother_intents(world, intents)
        self.assertEqual(mother.food_collected_count, 1)
        self.assertEqual(mother.food_inventory, 1)

        mother.energy = 50.0
        intents["intended_actions"][mother] = "eat"
        apply_mother_intents(world, intents)
        self.assertEqual(mother.food_eaten_count, 1)
        self.assertEqual(mother.food_energy_gained, 10.0)

    def test_world_rejects_negative_threat_injury_rate(self):
        with self.assertRaises(ValueError):
            make_world((0, 0), [(4, 4)], threat_injury_per_tick=-1.0)

    def test_protect_goal_stays_with_child_while_threat_is_near(self):
        world = make_world((2, 2), [(2, 3)], [(5, 3)])
        mother = world.mothers[0]
        child = world.children[0]

        goal, action, _ = _goal_protect(world, mother, child)

        self.assertEqual(goal, (mother.x, mother.y))
        self.assertIsNone(action)


if __name__ == "__main__":
    unittest.main()
