"""
Improved Q-Learning evaluation for One-Way Traffic RL Simulation.

Run from the project root:
    python evaluation.py

The script compares:
  1. The trained greedy Q-Learning policy (epsilon = 0; no learning).
  2. The fixed Automatic policy from simulation.py (RED 5s, GREEN 8s).

Evaluation design:
  - 50 independently generated traffic-demand scenarios.
  - Each scenario is replayed for BOTH controllers (matched comparison).
  - Different scenarios use different random seeds and arrival patterns.
  - The environment is reset at the beginning of every controller/episode run.
  - The trained Q-table is read only; it is never saved or modified.
  - States absent from the Q-table use KEEP as a deterministic fallback and
    are counted transparently in the output.

Outputs:
  results/q_learning_evaluation_results.csv
  results/q_learning_evaluation_summary.csv
  results/q_learning_evaluation_comparison.png
"""

import ast
import csv
import json
import os
import random
import statistics

import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------
# SETTINGS MATCHED TO simulation.py
# --------------------------------------------------

Q_TABLE_PATH = os.path.join("models", "q_table.json")
RESULTS_DIR = "results"

EPISODES = 50
EPISODE_DURATION = 60.0
FPS = 60
DT = 1.0 / FPS

WIDTH = 1100
STOP_LINE = 790
VEHICLE_LENGTH = 45
VEHICLE_SPEED_PER_FRAME = 3.5
MIN_GAP = 18

YELLOW_DURATION = 3.0
RL_DECISION_INTERVAL = 2.0
MIN_SIGNAL_DURATION = 2.0
MAX_RED_DURATION = 15.0

AUTO_RED_DURATION = 5.0
AUTO_GREEN_DURATION = 8.0

BASE_RANDOM_SEED = 20261225

CSV_PATH = os.path.join(RESULTS_DIR, "q_learning_evaluation_results.csv")
SUMMARY_CSV_PATH = os.path.join(RESULTS_DIR, "q_learning_evaluation_summary.csv")
GRAPH_PATH = os.path.join(RESULTS_DIR, "q_learning_evaluation_comparison.png")

# Four demand profiles are mixed across the 50 scenarios.
DEMAND_PROFILES = ("LIGHT", "NORMAL", "HEAVY", "BURST")


# --------------------------------------------------
# Q-TABLE
# --------------------------------------------------

def load_q_table(filename):
    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Q-table not found: {filename}\n"
            "Make sure models/q_table.json exists."
        )

    with open(filename, "r", encoding="utf-8") as file:
        data = json.load(file)

    q_table = {}
    for state_text, values in data.get("q_table", {}).items():
        state = ast.literal_eval(state_text)
        q_values = np.asarray(values, dtype=float)

        if q_values.shape != (2,):
            raise ValueError(
                f"Invalid Q-values for {state}: expected [KEEP, CHANGE]."
            )

        q_table[state] = q_values

    if not q_table:
        raise ValueError("The Q-table is empty.")

    return q_table


def encode_state(queue_length, signal, signal_duration):
    """Keep the state discretization identical to models/q_learning.py."""
    if queue_length == 0:
        queue = 0
    elif queue_length <= 3:
        queue = 1
    elif queue_length <= 6:
        queue = 2
    else:
        queue = 3

    if signal_duration < 5:
        duration = 0
    elif signal_duration < 10:
        duration = 1
    elif signal_duration < 15:
        duration = 2
    else:
        duration = 3

    return (queue, signal, duration)


def select_greedy_action(q_table, state):
    # np.argmax has the same tie behaviour as QLearningAgent.choose_action.
    if state not in q_table:
        return "KEEP", True

    action_index = int(np.argmax(q_table[state]))
    return ("KEEP" if action_index == 0 else "CHANGE"), False


# --------------------------------------------------
# TRAFFIC DEMAND SCENARIOS
# --------------------------------------------------

def generate_arrival_schedule(episode, seed):
    """
    Pre-generate vehicle arrival times independently of either controller.
    The exact same schedule is replayed for Q-Learning and Automatic.
    """
    rng = random.Random(seed)
    profile = DEMAND_PROFILES[(episode - 1) % len(DEMAND_PROFILES)]

    arrival_times = []
    arrival_time = 0.0

    while arrival_time < EPISODE_DURATION:
        if profile == "LIGHT":
            headway = rng.uniform(2.5, 3.5)
        elif profile == "NORMAL":
            headway = rng.uniform(1.5, 2.1)
        elif profile == "HEAVY":
            headway = rng.uniform(0.9, 1.4)
        else:  # BURST: alternating busy and quiet periods
            if rng.random() < 0.65:
                headway = rng.uniform(0.8, 1.25)
            else:
                headway = rng.uniform(2.2, 3.2)

        arrival_time += headway
        if arrival_time < EPISODE_DURATION:
            arrival_times.append(round(arrival_time, 4))

    return profile, arrival_times


# --------------------------------------------------
# SIMULATION ENVIRONMENT
# --------------------------------------------------

class Vehicle:
    def __init__(self):
        self.x = -VEHICLE_LENGTH
        self.waiting_time = 0.0
        self.stopped = False

    def update(self, vehicles, current_signal):
        next_x = self.x + VEHICLE_SPEED_PER_FRAME
        can_cross = current_signal == "GREEN"

        front_vehicle = None
        for other in vehicles:
            if other is self:
                continue
            if other.x > self.x:
                if front_vehicle is None or other.x < front_vehicle.x:
                    front_vehicle = other

        if front_vehicle is not None:
            maximum_x = front_vehicle.x - VEHICLE_LENGTH - MIN_GAP
            next_x = min(next_x, maximum_x)

        if not can_cross:
            stop_position = STOP_LINE - VEHICLE_LENGTH
            if self.x <= stop_position:
                next_x = min(next_x, stop_position)

        if next_x > self.x:
            self.x = next_x
            self.stopped = False
        else:
            self.stopped = True
            self.waiting_time += DT

        return self.x > WIDTH


def traffic_metrics(vehicles):
    queue_length = sum(
        1 for vehicle in vehicles
        if vehicle.stopped and vehicle.x < STOP_LINE
    )
    waiting_vehicles = [vehicle for vehicle in vehicles if vehicle.stopped]
    average_waiting = (
        sum(vehicle.waiting_time for vehicle in waiting_vehicles)
        / len(waiting_vehicles)
        if waiting_vehicles else 0.0
    )
    return queue_length, average_waiting, len(vehicles)


def transition_target(signal):
    if signal == "RED":
        return "GREEN"
    if signal == "GREEN":
        return "RED"
    return None


def run_episode(controller, q_table, arrival_times, episode, profile):
    """
    Runs one clean episode. No training/learning occurs during evaluation.
    """
    vehicles = []
    signal = "RED"
    signal_timer = 0.0
    pending_signal = None

    arrival_index = 0
    total_passed = 0
    total_waiting_time = 0.0

    queue_sum = 0.0
    average_waiting_sum = 0.0
    sample_count = 0

    unseen_state_decisions = 0
    rl_decisions = 0
    signal_changes = 0
    spawned_vehicles = 0

    total_ticks = int(EPISODE_DURATION * FPS)

    for tick in range(total_ticks):
        current_time = (tick + 1) * DT

        # Signal controller
        if signal == "YELLOW":
            signal_timer += DT
            if signal_timer >= YELLOW_DURATION:
                signal = pending_signal
                pending_signal = None
                signal_timer = 0.0

        elif controller == "AUTOMATIC":
            signal_timer += DT

            if signal == "RED" and signal_timer >= AUTO_RED_DURATION:
                pending_signal = transition_target(signal)
                signal = "YELLOW"
                signal_timer = 0.0
                signal_changes += 1

            elif signal == "GREEN" and signal_timer >= AUTO_GREEN_DURATION:
                pending_signal = transition_target(signal)
                signal = "YELLOW"
                signal_timer = 0.0
                signal_changes += 1

        else:
            signal_timer += DT
            # Same 2-second decision cadence as simulation.py.
            if (tick + 1) % int(RL_DECISION_INTERVAL * FPS) == 0:
                queue_length, _, _ = traffic_metrics(vehicles)
                state = encode_state(queue_length, signal, signal_timer)
                action, unseen = select_greedy_action(q_table, state)

                rl_decisions += 1
                if unseen:
                    unseen_state_decisions += 1

                # Same safety override as simulation.py.
                if signal == "RED" and signal_timer >= MAX_RED_DURATION:
                    action = "CHANGE"

                if action == "CHANGE" and signal_timer >= MIN_SIGNAL_DURATION:
                    pending_signal = transition_target(signal)
                    if pending_signal is not None:
                        signal = "YELLOW"
                        signal_timer = 0.0
                        signal_changes += 1

        # Spawn according to the pre-generated arrival schedule.
        # If the entry area is blocked, retain the pending arrival until clear.
        if arrival_index < len(arrival_times):
            if current_time >= arrival_times[arrival_index]:
                can_spawn = (
                    not vehicles
                    or vehicles[0].x > VEHICLE_LENGTH + MIN_GAP
                )
                if can_spawn:
                    vehicles.append(Vehicle())
                    spawned_vehicles += 1
                    arrival_index += 1

        # Move vehicles. The list order mirrors simulation.py.
        remaining_vehicles = []
        for vehicle in vehicles:
            if vehicle.update(vehicles, signal):
                total_passed += 1
            else:
                remaining_vehicles.append(vehicle)
        vehicles = remaining_vehicles

        queue_length, average_waiting, _ = traffic_metrics(vehicles)
        waiting_now = sum(1 for vehicle in vehicles if vehicle.stopped)

        queue_sum += queue_length
        average_waiting_sum += average_waiting
        sample_count += 1
        total_waiting_time += waiting_now * DT

    return {
        "controller": controller,
        "episode": episode,
        "demand_profile": profile,
        "duration_seconds": EPISODE_DURATION,
        "vehicles_spawned": spawned_vehicles,
        "vehicles_passed": total_passed,
        "average_queue_length": round(queue_sum / max(sample_count, 1), 4),
        "average_waiting_time_seconds": round(
            average_waiting_sum / max(sample_count, 1), 4
        ),
        "total_waiting_time_seconds": round(total_waiting_time, 3),
        "vehicles_remaining": len(vehicles),
        "signal_changes": signal_changes,
        "rl_decisions": rl_decisions,
        "unseen_state_decisions": unseen_state_decisions,
    }


# --------------------------------------------------
# OUTPUTS
# --------------------------------------------------

def save_episode_results(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fieldnames = [
        "controller",
        "episode",
        "demand_profile",
        "duration_seconds",
        "vehicles_spawned",
        "vehicles_passed",
        "average_queue_length",
        "average_waiting_time_seconds",
        "total_waiting_time_seconds",
        "vehicles_remaining",
        "signal_changes",
        "rl_decisions",
        "unseen_state_decisions",
    ]

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def calculate_summary(rows):
    summary = {}
    for controller in ("Q-LEARNING", "AUTOMATIC"):
        selected = [row for row in rows if row["controller"] == controller]
        summary[controller] = {
            "episodes": len(selected),
            "average_vehicles_spawned": statistics.mean(
                row["vehicles_spawned"] for row in selected
            ),
            "average_vehicles_passed": statistics.mean(
                row["vehicles_passed"] for row in selected
            ),
            "average_queue_length": statistics.mean(
                row["average_queue_length"] for row in selected
            ),
            "average_waiting_time_seconds": statistics.mean(
                row["average_waiting_time_seconds"] for row in selected
            ),
            "average_total_waiting_time_seconds": statistics.mean(
                row["total_waiting_time_seconds"] for row in selected
            ),
            "average_vehicles_remaining": statistics.mean(
                row["vehicles_remaining"] for row in selected
            ),
        }

    return summary


def save_summary(summary):
    fieldnames = [
        "controller",
        "episodes",
        "average_vehicles_spawned",
        "average_vehicles_passed",
        "average_queue_length",
        "average_waiting_time_seconds",
        "average_total_waiting_time_seconds",
        "average_vehicles_remaining",
    ]

    with open(SUMMARY_CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for controller, metrics in summary.items():
            writer.writerow({"controller": controller, **metrics})


def create_graph(summary):
    labels = [
        "Vehicles passed",
        "Average queue",
        "Average waiting (s)",
        "Total waiting (s)",
    ]
    q = summary["Q-LEARNING"]
    a = summary["AUTOMATIC"]

    q_values = [
        q["average_vehicles_passed"],
        q["average_queue_length"],
        q["average_waiting_time_seconds"],
        q["average_total_waiting_time_seconds"],
    ]
    a_values = [
        a["average_vehicles_passed"],
        a["average_queue_length"],
        a["average_waiting_time_seconds"],
        a["average_total_waiting_time_seconds"],
    ]

    positions = np.arange(len(labels))
    bar_width = 0.36

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.bar(positions - bar_width / 2, q_values, bar_width, label="Q-Learning")
    axis.bar(positions + bar_width / 2, a_values, bar_width, label="Automatic")
    axis.set_title("Q-Learning vs Automatic: 50 Matched Traffic Scenarios")
    axis.set_ylabel("Mean value across evaluation episodes")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=10, ha="right")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(GRAPH_PATH, dpi=160)
    plt.close(figure)


def print_report(summary, rows, q_table):
    q = summary["Q-LEARNING"]
    a = summary["AUTOMATIC"]

    print("\n" + "=" * 72)
    print("Q-LEARNING MODEL EVALUATION - MATCHED TRAFFIC SCENARIOS")
    print("=" * 72)
    print(f"Episodes per controller : {EPISODES}")
    print(f"Episode duration        : {EPISODE_DURATION:.0f} seconds")
    print(f"Loaded Q-table states   : {len(q_table)}")
    print("Exploration             : Disabled (epsilon = 0)")
    print("Learning                : Disabled")
    print("Traffic profiles        : LIGHT / NORMAL / HEAVY / BURST")
    print("-" * 72)
    print(f"{'Metric':38s} {'Q-Learning':>14s} {'Automatic':>14s}")

    metrics = [
        ("Average vehicles spawned", "average_vehicles_spawned"),
        ("Average vehicles passed", "average_vehicles_passed"),
        ("Average queue length", "average_queue_length"),
        ("Average waiting time (s)", "average_waiting_time_seconds"),
        ("Total waiting time (s)", "average_total_waiting_time_seconds"),
        ("Vehicles remaining", "average_vehicles_remaining"),
    ]

    for label, key in metrics:
        print(f"{label:38s} {q[key]:14.3f} {a[key]:14.3f}")

    q_rows = [row for row in rows if row["controller"] == "Q-LEARNING"]
    unseen = sum(row["unseen_state_decisions"] for row in q_rows)
    decisions = sum(row["rl_decisions"] for row in q_rows)

    print("-" * 72)
    print(f"Unseen-state decisions: {unseen} / {decisions}")
    print(f"Episode CSV  : {CSV_PATH}")
    print(f"Summary CSV  : {SUMMARY_CSV_PATH}")
    print(f"Comparison graph: {GRAPH_PATH}")
    print("=" * 72)

    if unseen:
        print(
            "NOTE: Some encountered states were absent from the trained Q-table. "
            "Those decisions used KEEP as a deterministic fallback."
        )

    print(
        "\nInterpretation: higher vehicles-passed and lower queue/waiting "
        "metrics are generally preferable. Consider all metrics together."
    )


def main():
    q_table = load_q_table(Q_TABLE_PATH)
    all_rows = []

    print("Starting improved evaluation...")
    print(f"Loaded {len(q_table)} Q-table states.")
    print("Each episode uses a different traffic-demand scenario.")
    print("Both controllers receive the same arrival schedule per episode.\n")

    for episode in range(1, EPISODES + 1):
        seed = BASE_RANDOM_SEED + episode
        profile, arrivals = generate_arrival_schedule(episode, seed)

        # Replay the exact same demand schedule for both controllers.
        q_result = run_episode(
            "Q-LEARNING", q_table, arrivals, episode, profile
        )
        auto_result = run_episode(
            "AUTOMATIC", q_table, arrivals, episode, profile
        )

        all_rows.extend([q_result, auto_result])

        print(
            f"Episode {episode:02d}/{EPISODES} [{profile:6s}] | "
            f"Spawned={q_result['vehicles_spawned']:2d} | "
            f"Q-Learning passed={q_result['vehicles_passed']:2d}, "
            f"queue={q_result['average_queue_length']:.2f} | "
            f"Automatic passed={auto_result['vehicles_passed']:2d}, "
            f"queue={auto_result['average_queue_length']:.2f}"
        )

    summary = calculate_summary(all_rows)
    save_episode_results(all_rows)
    save_summary(summary)
    create_graph(summary)
    print_report(summary, all_rows, q_table)


if __name__ == "__main__":
    main()
