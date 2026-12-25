
import pygame
import random
import sys
import csv
import os

from models.q_learning import QLearningAgent

pygame.init()

# SCREEN AND COLORS
WIDTH, HEIGHT = 1100, 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("One-Way Traffic RL Simulation")
clock = pygame.time.Clock()

WHITE = (245, 245, 245)
BLACK = (20, 20, 20)
ROAD = (75, 75, 75)
RED = (220, 30, 30)
YELLOW = (255, 200, 0)
GREEN = (20, 190, 70)
BLUE = (40, 120, 230)

font = pygame.font.SysFont("Arial", 21)

# ROAD SETTINGS
ROAD_Y = 270
ROAD_HEIGHT = 170
STOP_LINE = 790

VEHICLE_SPEED = 3.5
VEHICLE_LENGTH = 45
VEHICLE_HEIGHT = 28
MIN_GAP = 18

# SIMULATION SETTINGS
signal = "RED"
vehicles = []

SPAWN_INTERVAL = 1.8
spawn_timer = 0.0
simulation_time = 0.0

total_passed = 0
total_waiting_time = 0.0

# REWARD SETTINGS
PASS_REWARD = 10
QUEUE_REDUCTION_REWARD = 5
WAITING_PENALTY = 2

total_reward = 0.0
last_reward = 0.0
previous_queue = 0

# Q-LEARNING SETTINGS
agent = QLearningAgent()

rl_mode = False
auto_mode = False

signal_timer = 0.0
rl_decision_timer = 0.0

RL_DECISION_INTERVAL = 2.0
MIN_SIGNAL_DURATION = 2.0
MAX_RED_DURATION = 15.0  # Safety limit: RED cannot remain active longer than this
YELLOW_DURATION = 3.0

previous_state = None
previous_action = None
accumulated_reward = 0.0

pending_signal = None

# TRAINING PERFORMANCE TRACKING
EPISODE_DURATION = 60.0  # simulated seconds per training episode
RESULTS_DIR = "results"
TRAINING_CSV = os.path.join(RESULTS_DIR, "q_learning_training_results.csv")
TRAINING_GRAPH = os.path.join(RESULTS_DIR, "q_learning_training_performance.png")

episode_number = 1
episode_elapsed = 0.0
episode_reward = 0.0
episode_queue_total = 0.0
episode_waiting_total = 0.0
episode_vehicle_total = 0.0
episode_samples = 0
episode_passed_start = 0
training_writer = None
training_file = None


# ==================================================
# VEHICLE CLASS
# ==================================================

class Vehicle:

    def __init__(self):

        self.x = -VEHICLE_LENGTH
        self.y = ROAD_Y + 75

        self.speed = VEHICLE_SPEED
        self.waiting_time = 0.0
        self.stopped = False

        self.color = random.choice([
            BLUE,
            (230, 130, 30),
            (140, 70, 200),
            (30, 160, 160),
            (190, 60, 90)
        ])

    def draw(self):

        pygame.draw.rect(
            screen,
            self.color,
            (
                int(self.x),
                self.y,
                VEHICLE_LENGTH,
                VEHICLE_HEIGHT
            ),
            border_radius=6
        )

        pygame.draw.rect(
            screen,
            (190, 220, 240),
            (
                int(self.x) + 25,
                self.y + 5,
                12,
                18
            ),
            border_radius=3
        )

    def update(self, current_signal, dt):

        global total_passed, total_waiting_time

        next_x = self.x + self.speed

        # IMPORTANT:
        # Vehicles can move ONLY on GREEN.
        can_cross = current_signal == "GREEN"

        front_vehicle = None

        for other in vehicles:

            if other is self:
                continue

            if other.x > self.x:

                if (
                    front_vehicle is None
                    or other.x < front_vehicle.x
                ):
                    front_vehicle = other

        # Maintain safe distance
        if front_vehicle is not None:

            maximum_x = (
                front_vehicle.x
                - VEHICLE_LENGTH
                - MIN_GAP
            )

            next_x = min(next_x, maximum_x)

        # Stop before traffic light
        if not can_cross:

            stop_position = STOP_LINE - VEHICLE_LENGTH

            if self.x <= stop_position:
                next_x = min(next_x, stop_position)

        if next_x > self.x:

            self.x = next_x
            self.stopped = False

        else:

            self.stopped = True
            self.waiting_time += dt
            total_waiting_time += dt

        if self.x > WIDTH:

            total_passed += 1
            return True

        return False


# ==================================================
# STATE INFORMATION
# ==================================================

def get_state():

    queue_length = sum(
        1 for v in vehicles
        if v.stopped and v.x < STOP_LINE
    )

    waiting_vehicles = sum(
        1 for v in vehicles
        if v.stopped
    )

    average_waiting = 0.0

    if waiting_vehicles > 0:

        average_waiting = sum(
            v.waiting_time for v in vehicles
            if v.stopped
        ) / waiting_vehicles

    return {
        "queue_length": queue_length,
        "waiting_vehicles": waiting_vehicles,
        "average_waiting": average_waiting,
        "signal": signal,
        "vehicles_in_simulation": len(vehicles),
        "vehicles_passed": total_passed
    }


# ==================================================
# REWARD CALCULATION
# ==================================================

def calculate_reward(dt):

    global total_reward
    global last_reward
    global previous_queue

    state = get_state()
    current_queue = state["queue_length"]

    passed_reward = PASS_REWARD * (
        total_passed - calculate_reward.previous_passed
    )

    queue_reduction = max(
        0,
        previous_queue - current_queue
    )

    reduction_reward = (
        QUEUE_REDUCTION_REWARD * queue_reduction
    )

    waiting_penalty = (
        WAITING_PENALTY
        * state["waiting_vehicles"]
        * dt
    )

    last_reward = (
        passed_reward
        + reduction_reward
        - waiting_penalty
    )

    total_reward += last_reward

    previous_queue = current_queue
    calculate_reward.previous_passed = total_passed

    return last_reward


calculate_reward.previous_passed = 0


# ==================================================
# TRAFFIC LIGHT TRANSITION
# ==================================================

def start_transition():

    global signal
    global signal_timer
    global pending_signal

    if signal == "RED":
        pending_signal = "GREEN"

    elif signal == "GREEN":
        pending_signal = "RED"

    else:
        return

    signal = "YELLOW"
    signal_timer = 0.0


def update_transition(dt):

    global signal
    global signal_timer
    global pending_signal

    signal_timer += dt

    if signal == "YELLOW":

        if signal_timer >= YELLOW_DURATION:

            signal = pending_signal
            pending_signal = None
            signal_timer = 0.0


# ==================================================
# Q-LEARNING CONTROL
# ==================================================

def update_rl(dt):

    global signal
    global signal_timer
    global rl_decision_timer
    global previous_state
    global previous_action
    global accumulated_reward

    # Accumulate rewards during every signal phase, including YELLOW.
    accumulated_reward += last_reward

    # Complete yellow phase before another decision
    if signal == "YELLOW":
        update_transition(dt)
        return

    signal_timer += dt
    rl_decision_timer += dt

    if rl_decision_timer < RL_DECISION_INTERVAL:
        return

    rl_decision_timer = 0.0

    state_info = get_state()

    current_state = agent.get_state(
        state_info["queue_length"],
        signal,
        signal_timer
    )

    if previous_state is not None:

        agent.learn(
            previous_state,
            previous_action,
            accumulated_reward,
            current_state
        )

    accumulated_reward = 0.0

    action = agent.choose_action(current_state)

    # Safety override: prevent the agent from keeping the signal RED forever.
    # The forced action is also stored so Q-learning learns from the action
    # that was actually executed by the environment.
    if signal == "RED" and signal_timer >= MAX_RED_DURATION:
        action = "CHANGE"

    if action == "CHANGE" and signal_timer >= MIN_SIGNAL_DURATION:
        start_transition()

    previous_state = current_state
    previous_action = action

    agent.decay_epsilon()


# ==================================================
# TRAINING PERFORMANCE TRACKING
# ==================================================

def start_training_log():
    global training_file, training_writer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    training_file = open(TRAINING_CSV, "w", newline="", encoding="utf-8")
    fieldnames = [
        "episode",
        "episode_duration",
        "total_reward",
        "average_queue_length",
        "average_waiting_time",
        "average_vehicles",
        "vehicles_passed",
        "epsilon"
    ]
    training_writer = csv.DictWriter(training_file, fieldnames=fieldnames)
    training_writer.writeheader()
    training_file.flush()


def finish_episode():
    global episode_number, episode_elapsed, episode_reward
    global episode_queue_total, episode_waiting_total
    global episode_vehicle_total, episode_samples, episode_passed_start

    if training_writer is None or episode_samples == 0:
        return

    row = {
        "episode": episode_number,
        "episode_duration": round(episode_elapsed, 2),
        "total_reward": round(episode_reward, 3),
        "average_queue_length": round(episode_queue_total / episode_samples, 3),
        "average_waiting_time": round(episode_waiting_total / episode_samples, 3),
        "average_vehicles": round(episode_vehicle_total / episode_samples, 3),
        "vehicles_passed": total_passed - episode_passed_start,
        "epsilon": round(agent.epsilon, 4)
    }
    training_writer.writerow(row)
    training_file.flush()

    print(
        f"Episode {episode_number} | "
        f"Reward: {row['total_reward']} | "
        f"Avg Queue: {row['average_queue_length']} | "
        f"Avg Waiting: {row['average_waiting_time']} | "
        f"Passed: {row['vehicles_passed']} | "
        f"Epsilon: {row['epsilon']}"
    )

    episode_number += 1
    episode_elapsed = 0.0
    episode_reward = 0.0
    episode_queue_total = 0.0
    episode_waiting_total = 0.0
    episode_vehicle_total = 0.0
    episode_samples = 0
    episode_passed_start = total_passed


def update_training_metrics(dt):
    global episode_elapsed, episode_reward
    global episode_queue_total, episode_waiting_total
    global episode_vehicle_total, episode_samples

    if not rl_mode:
        return

    state = get_state()
    episode_elapsed += dt
    episode_reward += last_reward
    episode_queue_total += state["queue_length"]
    episode_waiting_total += state["average_waiting"]
    episode_vehicle_total += state["vehicles_in_simulation"]
    episode_samples += 1

    if episode_elapsed >= EPISODE_DURATION:
        finish_episode()


def save_training_graph():
    if not os.path.exists(TRAINING_CSV):
        return

    try:
        import matplotlib.pyplot as plt

        episodes = []
        rewards = []
        queues = []
        waiting = []

        with open(TRAINING_CSV, "r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                episodes.append(int(row["episode"]))
                rewards.append(float(row["total_reward"]))
                queues.append(float(row["average_queue_length"]))
                waiting.append(float(row["average_waiting_time"]))

        if not episodes:
            return

        os.makedirs(RESULTS_DIR, exist_ok=True)

        figure, axes = plt.subplots(3, 1, figsize=(10, 11))
        axes[0].plot(episodes, rewards)
        axes[0].set_title("Q-Learning: Total Reward per Episode")
        axes[0].set_xlabel("Episode")
        axes[0].set_ylabel("Total Reward")
        axes[0].grid(True)

        axes[1].plot(episodes, queues)
        axes[1].set_title("Average Queue Length per Episode")
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("Average Queue Length")
        axes[1].grid(True)

        axes[2].plot(episodes, waiting)
        axes[2].set_title("Average Waiting Time per Episode")
        axes[2].set_xlabel("Episode")
        axes[2].set_ylabel("Average Waiting Time (s)")
        axes[2].grid(True)

        figure.tight_layout()
        figure.savefig(TRAINING_GRAPH, dpi=150)
        plt.close(figure)
        print("Training graph saved:", TRAINING_GRAPH)

    except Exception as error:
        print("Could not create training graph:", error)


# ==================================================
# DRAW ROAD
# ==================================================

def draw_road():

    screen.fill(WHITE)

    pygame.draw.rect(
        screen,
        ROAD,
        (0, ROAD_Y, WIDTH, ROAD_HEIGHT)
    )

    for x in range(0, WIDTH, 90):

        pygame.draw.rect(
            screen,
            WHITE,
            (
                x,
                ROAD_Y + ROAD_HEIGHT // 2 - 3,
                45,
                6
            )
        )

    pygame.draw.line(
        screen,
        WHITE,
        (STOP_LINE, ROAD_Y),
        (STOP_LINE, ROAD_Y + ROAD_HEIGHT),
        5
    )

    pygame.draw.polygon(
        screen,
        YELLOW,
        [
            (120, ROAD_Y + 125),
            (155, ROAD_Y + 125),
            (155, ROAD_Y + 112),
            (180, ROAD_Y + 135),
            (155, ROAD_Y + 158),
            (155, ROAD_Y + 145),
            (120, ROAD_Y + 145)
        ]
    )


# ==================================================
# DRAW TRAFFIC LIGHT
# ==================================================

def draw_traffic_light():

    pygame.draw.rect(
        screen,
        BLACK,
        (850, 80, 105, 235),
        border_radius=15
    )

    light_colors = {
        "RED": RED if signal == "RED" else (75, 35, 35),
        "YELLOW": YELLOW if signal == "YELLOW" else (75, 65, 25),
        "GREEN": GREEN if signal == "GREEN" else (25, 70, 35)
    }

    pygame.draw.circle(
        screen, light_colors["RED"], (902, 125), 27
    )

    pygame.draw.circle(
        screen, light_colors["YELLOW"], (902, 195), 27
    )

    pygame.draw.circle(
        screen, light_colors["GREEN"], (902, 265), 27
    )


# ==================================================
# DASHBOARD
# ==================================================

def draw_dashboard():

    state = get_state()

    mode = (
        "Q-LEARNING"
        if rl_mode
        else "AUTOMATIC"
        if auto_mode
        else "MANUAL"
    )

    information = [

        ("ONE-WAY TRAFFIC - RL ENVIRONMENT", 30, 25),
        (f"Signal: {signal}", 30, 475),

        (
            f"Vehicles: {state['vehicles_in_simulation']}",
            30, 510
        ),

        (
            f"Queue length: {state['queue_length']}",
            350, 475
        ),

        (
            f"Vehicles passed: {total_passed}",
            350, 510
        ),

        (
            f"Waiting time: {total_waiting_time:.1f}s",
            700, 475
        ),

        (
            f"Average waiting: {state['average_waiting']:.1f}s",
            700, 510
        ),

        (f"Latest reward: {last_reward:.2f}", 30, 550),
        (f"Total reward: {total_reward:.2f}", 350, 550),

        (
            f"Simulation time: {simulation_time:.1f}s",
            700, 550
        ),

        (
            f"Mode: {mode} | Epsilon: {agent.epsilon:.3f}",
            30, 585
        ),

        (
            "R = Red | Y = Yellow | G = Green | SPACE = Auto | L = Q-Learning",
            30, 610
        )
    ]

    for text, x, y in information:

        rendered = font.render(text, True, BLACK)
        screen.blit(rendered, (x, y))


# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    global signal
    global spawn_timer
    global simulation_time
    global auto_mode
    global rl_mode
    global signal_timer
    global previous_state
    global previous_action
    global accumulated_reward
    global rl_decision_timer
    global pending_signal

    running = True
    start_training_log()
    last_time = pygame.time.get_ticks()

    try:

        while running:

            current_time = pygame.time.get_ticks()

            dt = min(
                (current_time - last_time) / 1000,
                0.05
            )

            last_time = current_time
            simulation_time += dt

            # EVENTS
            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    running = False

                if event.type == pygame.KEYDOWN:

                    if event.key == pygame.K_r:

                        signal = "RED"
                        pending_signal = None
                        signal_timer = 0.0
                        auto_mode = False
                        rl_mode = False

                    elif event.key == pygame.K_y:

                        signal = "YELLOW"
                        pending_signal = "GREEN"
                        signal_timer = 0.0
                        auto_mode = False
                        rl_mode = False

                    elif event.key == pygame.K_g:

                        signal = "GREEN"
                        pending_signal = None
                        signal_timer = 0.0
                        auto_mode = False
                        rl_mode = False

                    elif event.key == pygame.K_SPACE:

                        auto_mode = not auto_mode
                        rl_mode = False
                        signal_timer = 0.0
                        pending_signal = None

                    elif event.key == pygame.K_l:

                        rl_mode = not rl_mode
                        auto_mode = False

                        previous_state = None
                        previous_action = None

                        accumulated_reward = 0.0
                        rl_decision_timer = 0.0
                        signal_timer = 0.0
                        pending_signal = None

            # AUTOMATIC MODE
            if auto_mode:

                if signal == "YELLOW":

                    update_transition(dt)

                else:

                    signal_timer += dt

                    if signal == "RED" and signal_timer >= 5:
                        start_transition()

                    elif signal == "GREEN" and signal_timer >= 8:
                        start_transition()

            # Q-LEARNING MODE
            elif rl_mode:

                update_rl(dt)

            # VEHICLE GENERATION
            spawn_timer += dt

            if spawn_timer >= SPAWN_INTERVAL:

                can_spawn = (
                    not vehicles
                    or vehicles[0].x > VEHICLE_LENGTH + MIN_GAP
                )

                if can_spawn:

                    vehicles.append(Vehicle())
                    spawn_timer = 0.0

            # UPDATE VEHICLES
            remaining_vehicles = []

            for vehicle in vehicles:

                exited = vehicle.update(signal, dt)

                if not exited:
                    remaining_vehicles.append(vehicle)

            vehicles[:] = remaining_vehicles

            # REWARD CALCULATION
            calculate_reward(dt)
            update_training_metrics(dt)

            # DRAW
            draw_road()

            for vehicle in vehicles:
                vehicle.draw()

            draw_traffic_light()
            draw_dashboard()

            pygame.display.flip()
            clock.tick(60)

    finally:
        # Save the final incomplete episode as well.
        finish_episode()

        agent.save()

        if training_file is not None:
            training_file.close()

        save_training_graph()
        pygame.quit()

    sys.exit()


if __name__ == "__main__":
    main()
