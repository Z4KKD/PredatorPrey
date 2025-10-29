"""Entry point for the predator-prey simulation.

Run this module to start the simulation. If pygame is not installed the
script will fall back to a text-only simulation (prints) but still run the
logic so the code remains usable for testing.
"""
from __future__ import annotations
import argparse
import sys
from predator_prey.environment import Environment
from predator_prey.simulation import Simulation
from predator_prey.agents import QPredator, QPrey
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Predator-Prey Simulation")
    parser.add_argument("--width", type=int, default=25, help="Grid width")
    parser.add_argument("--height", type=int, default=25, help="Grid height")
    parser.add_argument("--fps", type=int, default=20, help="Frames per second for visualization")
    parser.add_argument("--rounds", type=int, default=3, help="Number of rounds to run")
    parser.add_argument("--train-rounds", type=int, default=0, help="Number of training rounds to run headless before visualizing")
    parser.add_argument("--obstacles", type=int, default=15, help="Number of random obstacles to place in the grid")
    parser.add_argument("--learn", action="store_true", help="Enable Q-learning agents (predator and prey) during training")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--visualize-after-train", action="store_true", help="If set, show learned policy rounds after training")
    parser.add_argument("--num-predators", type=int, default=3, help="Number of predators to spawn per round")
    parser.add_argument("--num-prey", type=int, default=3, help="Number of prey to spawn per round")
    parser.add_argument("--traps", type=int, default=10, help="Number of random traps to place in the grid")
    parser.add_argument("--hide-spots", type=int, default=10, help="Number of random hide spots to place in the grid (blocks predators only)")
    parser.add_argument("--save-q-dir", type=str, default=None, help="Directory to save learned Q-tables after training")
    parser.add_argument("--load-q-dir", type=str, default=None, help="Directory to load existing Q-tables before training")
    parser.add_argument("--log", type=str, default=None, help="CSV path to append training/round logs")
    args = parser.parse_args()

    env = Environment(width=args.width, height=args.height, seed=args.seed)
    sim = Simulation(env, fps=args.fps)

    rng = np.random.default_rng(args.seed)

    if args.obstacles and args.obstacles > 0:
        env.add_random_obstacles(args.obstacles, seed=args.seed)
    if args.traps and args.traps > 0:
        env.add_random_traps(args.traps, slow_steps=2, seed=args.seed)
    if getattr(args, "hide_spots", None) and args.hide_spots > 0:
        env.add_random_hide_spots(args.hide_spots, seed=args.seed)

    visualizer = None
    try:
        # import local visualizer if available
        from visualization.pygame_visualizer import PygameVisualizer

        visualizer = PygameVisualizer(env)
    except Exception as e:  # keep broad to allow fallback when pygame not installed
        print("Pygame visualizer not available; running headless/text mode. Error:", e)

    try:
        if args.learn:
            # use Q-learning agents during training
            sim.run(visualizer=visualizer, rounds=args.rounds,
                    predator_cls=QPredator, prey_cls=QPrey,
                    train_rounds=args.train_rounds, visualize_after_train=args.visualize_after_train,
                    rng=rng, num_predators=args.num_predators, num_prey=args.num_prey,
                    log_path=args.log, save_q_dir=args.save_q_dir, load_q_dir=args.load_q_dir)
        else:
            sim.run(visualizer=visualizer, rounds=args.rounds, num_predators=args.num_predators, num_prey=args.num_prey, log_path=args.log)
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        if visualizer:
            try:
                visualizer.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
