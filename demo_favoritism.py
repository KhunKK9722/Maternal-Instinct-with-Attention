"""
Demonstration script for maternal instinct favoritism mechanism.
Compares target selection and completed care/feed actions across favoritism values.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'core'))

from world import World

def run_favoritism_test(favoritism_value, label, ticks=150):
    """Run a single favoritism test and return results."""

    world = World(
        grid_w=12,
        grid_h=12,
        mother_starts=[(6, 6)],
        child_start=[(4, 4), (8, 8)],  # C0 at (4,4), C1 at (8,8)
        food_positions=[(6, 3), (3, 6), (9, 9), (2, 2)],
        threat_starts=[(10, 2)],  # Add a threat to make protection behavior relevant
        seed=42,
        day_step=100,
        favoritism=favoritism_value,
        use_fixed_weights=True,
        plasticity_rule='outcome'
    )

    mother = world.mothers[0]
    child0 = world.children[0]  # C0
    child1 = world.children[1]  # C1

    # Track selections over time
    c0_selections = 0
    c1_selections = 0

    # Track average warmth (50 is ideal) and completed actions for each child.
    c0_warmth_total = 0
    c1_warmth_total = 0

    samples = 0

    for _ in range(ticks):
        # World.step updates agent states and selects the target once per tick.
        world.step(dt=0.1)

        # Count the target selected during this completed world step.
        if mother.target_child is not None:
            if mother.target_child.id == child0.id:
                c0_selections += 1
            elif mother.target_child.id == child1.id:
                c1_selections += 1

        # Accumulate state after the step and count actions that actually ran.
        c0_warmth_total += child0.warmth
        c1_warmth_total += child1.warmth
        samples += 1

    # Calculate averages
    avg_c0_warmth = c0_warmth_total / samples if samples > 0 else 50.0
    avg_c1_warmth = c1_warmth_total / samples if samples > 0 else 50.0

    total_selections = c0_selections + c1_selections
    c0_pct = (c0_selections / total_selections * 100) if total_selections > 0 else 0
    c1_pct = (c1_selections / total_selections * 100) if total_selections > 0 else 0
    c0_care = mother.child_action_counts["care"][child0.id]
    c1_care = mother.child_action_counts["care"][child1.id]
    c0_feed = mother.child_action_counts["feed"][child0.id]
    c1_feed = mother.child_action_counts["feed"][child1.id]

    print(f"{label:>15} | Favoritism: {favoritism_value:>+4.2f} | "
          f"Target C0/C1: {c0_pct:>5.1f}/{c1_pct:>5.1f}% | "
          f"Care C0/C1: {c0_care:>3}/{c1_care:<3} | "
          f"Feed C0/C1: {c0_feed:>3}/{c1_feed:<3} | "
          f"Mean warmth C0/C1: {avg_c0_warmth:>5.1f}/{avg_c1_warmth:>5.1f}")

    return {
        'favoritism': favoritism_value,
        'c0_pct': c0_pct,
        'c1_pct': c1_pct,
        'avg_c0_warmth': avg_c0_warmth,
        'avg_c1_warmth': avg_c1_warmth,
        'c0_selections': c0_selections,
        'c1_selections': c1_selections,
        'c0_care_actions': c0_care,
        'c1_care_actions': c1_care,
        'c0_feed_actions': c0_feed,
        'c1_feed_actions': c1_feed
    }

def main():
    print("Maternal Instinct Simulation - Favoritism Mechanism Demo")
    print("=" * 68)
    print("Compares target choices and completed care/feed actions across favoritism values.")
    print()
    print("Target share is not an action share; urgency and emergencies also affect selection.")
    print("-" * 68)

    # Test various favoritism values from -0.8 (strongly favor C1) to +0.8 (strongly favor C0)
    test_values = [
        (-0.8, "Strong C1 Bias"),
        (-0.5, "Moderate C1 Bias"),
        (-0.2, "Slight C1 Bias"),
        (0.0, "Equal (Baseline)"),
        (0.2, "Slight C0 Bias"),
        (0.5, "Moderate C0 Bias"),
        (0.8, "Strong C0 Bias")
    ]

    results = []
    for favoritism, label in test_values:
        result = run_favoritism_test(favoritism, label, ticks=120)
        results.append(result)

    print("-" * 68)
    print()
    print("Key Insights:")
    print("• Positive values raise C0's affinity; negative values raise C1's.")
    print("• Target selection uses urgency multiplied by affinity; emergencies override affinity.")
    print("• Favoritism changes affinity weights, not a guaranteed target/action percentage.")
    print("• Care/feed columns count completed actions; warmth is a need state (ideal=50).")
    print()
    print("To run the visual version (requires pygame):")
    print("  python run_gridworld.py --favoritism 0.2     # Prefer C0")
    print("  python run_gridworld.py --favoritism -0.2    # Prefer C1")
    print("  python run_gridworld.py                      # Equal attention (default)")

if __name__ == "__main__":
    main()