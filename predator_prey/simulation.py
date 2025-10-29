"""Simulation loop and orchestration for predator-prey rounds.

The simulation resets each round, steps agents until the predator catches
the prey (same cell) or until a maximum number of steps is reached.
"""
from __future__ import annotations
from typing import Optional, List, Tuple
import time
import numpy as np
import csv
import os
from datetime import datetime
from predator_prey.environment import Environment
from predator_prey.agents import Predator, Prey, QPredator, QPrey, QLearningAgent, Agent


class AgentProxy:
    """Minimal proxy that exposes a .pos attribute for learning updates."""

    def __init__(self, pos):
        self.pos = pos


class Simulation:
    """Run simulation rounds with optional visualizer.

    Args:
        env: Environment instance
        fps: frames per second
        max_steps: maximum steps per round before declaring prey survived
    """

    def __init__(self, env: Environment, fps: int = 10, max_steps: int = 500):
        self.env = env
        self.fps = fps
        self.max_steps = max_steps
        # default agent classes (can be overridden when calling run)
        self.predator_cls = Predator
        self.prey_cls = Prey
        # scoreboard across runs
        self.scoreboard = {"predator_wins": 0, "prey_survived": 0}

    def reset_round(self, predator_cls=None, prey_cls=None, rng=None) -> tuple[Predator, Prey]:
        """Create new predator and prey at random, distinct positions.

        Optionally supply classes to instantiate (e.g., QPredator/QPrey).
        """
        """Create a round with lists of predators and prey.

        This returns two lists: predators, preys. For backward compatibility
        with older code, when called with no numeric parameters it will
        produce one of each type.
        """
        predator_cls = predator_cls or self.predator_cls
        prey_cls = prey_cls or self.prey_cls
        # default single pair
        p_pos = self.env.random_position()
        q_pos = self.env.random_position()
        attempts = 0
        while q_pos == p_pos and attempts < 100:
            q_pos = self.env.random_position()
            attempts += 1

        def make_agent(cls, pos):
            if issubclass(cls, QLearningAgent):
                return cls(pos=pos, rng=(rng if rng is not None else None))
            return cls(pos=pos)

        return [make_agent(predator_cls, p_pos)], [make_agent(prey_cls, q_pos)]

    def reset_round_multi(self, num_predators: int, num_prey: int, predator_cls=None, prey_cls=None, rng=None) -> Tuple[List[Agent], List[Agent]]:
        predator_cls = predator_cls or self.predator_cls
        prey_cls = prey_cls or self.prey_cls
        predators: List[Agent] = []
        preys: List[Agent] = []
        for _ in range(num_predators):
            pos = self.env.random_position()
            if issubclass(predator_cls, QLearningAgent):
                predators.append(predator_cls(pos=pos, rng=(rng if rng is not None else None)))
            else:
                predators.append(predator_cls(pos=pos))
        for _ in range(num_prey):
            pos = self.env.random_position()
            if issubclass(prey_cls, QLearningAgent):
                preys.append(prey_cls(pos=pos, rng=(rng if rng is not None else None)))
            else:
                preys.append(prey_cls(pos=pos))
        return predators, preys

    def _step_and_learn(self, predator, prey, visualizer=None):
        """Perform one step for lists of predators & prey and handle learning.

        This method accepts either single-agent objects (backwards compat)
        or lists of agents. It returns (caught, num_alive_preys).
        """
        # support single-agent or list inputs
        single_mode = not isinstance(predator, list)
        if single_mode:
            predators = [predator]
            preys = [prey]
        else:
            predators = predator
            preys = prey

        # record previous positions for learning
        pred_before = [p.pos for p in predators]
        prey_before = [q.pos for q in preys]

        # predators act first
        pred_actions = []
        for i, p in enumerate(predators):
            a = p.step(self.env, None if not preys else self._nearest_agent(p, preys))
            pred_actions.append(a)

        # catches that happen immediately after predators move (before preys move)
        caught_map = {}  # prey_index -> predator_index who caught it
        for pi, prey_pos in enumerate(prey_before):
            for di, pred in enumerate(predators):
                if pred.pos == prey_pos:
                    caught_map[pi] = di
                    break

        # remove caught preys (highest index first)
        caught_indices = sorted(caught_map.keys(), reverse=True)
        for idx in caught_indices:
            del preys[idx]

        # now surviving preys act
        prey_actions = []
        for j, q in enumerate(preys):
            a = q.step(self.env, None if not predators else self._nearest_agent(q, predators))
            prey_actions.append(a)

        # additional catches: if any prey moved into a predator's cell
        additional_caught = []
        for j, q in enumerate(preys):
            for di, p in enumerate(predators):
                if p.pos == q.pos:
                    additional_caught.append((j, di))
                    break
        # remove these caught preys
        add_indices = sorted({j for j, _ in additional_caught}, reverse=True)
        for idx in add_indices:
            del preys[idx]

        # merge caught info: map predator -> number of catches
        predator_catch_counts = {i: 0 for i in range(len(predators))}
        for prey_idx, pred_idx in caught_map.items():
            predator_catch_counts[pred_idx] = predator_catch_counts.get(pred_idx, 0) + 1
        for _, pred_idx in additional_caught:
            predator_catch_counts[pred_idx] = predator_catch_counts.get(pred_idx, 0) + 1

        caught_any = len(caught_map) + len(additional_caught) > 0

        # Learning updates (reward shaping)
        # predator reward: +10 per catch, small negative per step
        # prey reward: -5 for being caught, tiny negative per step otherwise
        # Update predators
        for i, p in enumerate(predators):
            if isinstance(p, QLearningAgent):
                num_caught = predator_catch_counts.get(i, 0)
                # stronger per-step penalty to encourage active hunting
                reward = num_caught * 10.0 if num_caught > 0 else -0.02
                # the 'other' state before/after: use nearest prey positions if available
                other_before = AgentProxy(prey_before[0]) if prey_before else None
                other_after = AgentProxy(preys[0].pos) if preys else AgentProxy(p.pos)
                p.learn(self.env, other_before, pred_actions[i], reward, other_after)

        # Update preys (those that survived get small negative, caught ones get larger negative)
        # For simplicity we only update surviving preys (caught ones are removed)
        for j, q in enumerate(preys):
            if isinstance(q, QLearningAgent):
                reward = -0.001
                other_before = AgentProxy(pred_before[0]) if pred_before else None
                other_after = AgentProxy(predators[0].pos) if predators else None
                q.learn(self.env, other_before, prey_actions[j], reward, other_after)

        # draw if needed (use first predator/prey for legacy draw signature)
        if visualizer:
            info = {
                "step": None,
                "max_steps": self.max_steps,
                "scoreboard": getattr(self, "scoreboard", None),
                "num_predators": len(predators),
                "num_prey": len(preys),
            }
            # draw primary predator and primary prey for clarity
            visualizer.draw(self.env, predators[0], preys[0] if preys else predators[0], info)
        return caught_any, len(preys)

    def _nearest_agent(self, agent: Agent, others: List[Agent]) -> Agent:
        """Return the nearest agent from others to the given agent by Manhattan distance."""
        best = None
        best_d = None
        for o in others:
            d = self.env.manhattan_distance(agent.pos, o.pos)
            if best is None or d < best_d:
                best = o
                best_d = d
        return best

    def run(self, visualizer: Optional[object] = None, rounds: int = 1, *,
        predator_cls=None, prey_cls=None,
        train_rounds: int = 0, visualize_after_train: bool = True,
        rng: np.random.Generator | None = None,
        num_predators: int = 1, num_prey: int = 1,
        log_path: str | None = None,
        save_q_dir: str | None = None,
        load_q_dir: str | None = None):
        """Run the simulation for a number of rounds.

        If a visualizer is provided, it will be called to draw each frame.
        The visualizer is expected to implement `draw(env, predator, prey, info)`
        and `show_message(text)` methods. This keeps the simulation decoupled
        from any specific rendering library.
        """
        # Training phase (fast, headless)
        # Optionally load existing Q-tables (shared across agents)
        if load_q_dir:
            pred_npz = os.path.join(load_q_dir, "predator.npz")
            prey_npz = os.path.join(load_q_dir, "prey.npz")
        else:
            pred_npz = prey_npz = None

        if train_rounds and train_rounds > 0:
            print(f"Starting training for {train_rounds} rounds (headless)...")
            # prepare log file
            if log_path:
                new_log = not os.path.exists(log_path)
                log_f = open(log_path, "a", newline="")
                csvw = csv.writer(log_f)
                if new_log:
                    csvw.writerow(["timestamp", "episode", "num_predators", "num_prey", "result", "steps"])
            else:
                csvw = None

            last_predators = None
            last_preys = None
            for ep in range(train_rounds):
                predators, preys = self.reset_round_multi(num_predators, num_prey, predator_cls=predator_cls or self.predator_cls,
                                                          prey_cls=prey_cls or self.prey_cls,
                                                          rng=rng)
                last_predators = predators
                last_preys = preys
                # if loading q-tables, apply them to Q agents
                if pred_npz:
                    for p in predators:
                        if isinstance(p, QLearningAgent) and os.path.exists(pred_npz):
                            try:
                                p.load(pred_npz)
                            except Exception:
                                pass
                if prey_npz:
                    for q in preys:
                        if isinstance(q, QLearningAgent) and os.path.exists(prey_npz):
                            try:
                                q.load(prey_npz)
                            except Exception:
                                pass

                step = 0
                while step < self.max_steps and (len(preys) > 0):
                    _, _ = self._step_and_learn(predators, preys, visualizer=None)
                    step += 1

                # tiny epsilon decay for learning agents
                for agent in predators + preys:
                    if isinstance(agent, QLearningAgent):
                        agent.epsilon = max(0.01, agent.epsilon * 0.999)

                # record episode result
                result = "prey_survived" if len(preys) > 0 else "predator_wins"
                if csvw:
                    csvw.writerow([datetime.utcnow().isoformat(), ep + 1, num_predators, num_prey, result, step])

            # save Q-tables if requested (use last trained agents)
            if save_q_dir and last_predators is not None and last_preys is not None:
                os.makedirs(save_q_dir, exist_ok=True)
                pred_save = os.path.join(save_q_dir, "predator.npz")
                prey_save = os.path.join(save_q_dir, "prey.npz")
                # save first Q agent's table of each type (if exists)
                for p in last_predators:
                    if isinstance(p, QLearningAgent):
                        try:
                            p.save(pred_save)
                        except Exception:
                            pass
                        break
                for q in last_preys:
                    if isinstance(q, QLearningAgent):
                        try:
                            q.save(prey_save)
                        except Exception:
                            pass
                        break

            # close log file
            if log_path:
                log_f.close()

            print("Training completed.")

            # if requested, visualize some rounds with the learned policies
            if visualize_after_train and visualizer:
                print("Visualizing learned policies...")
                # lower epsilon to prefer greedy actions
                # create visual rounds using learned Q-tables
                for r in range(rounds):
                    predators, preys = self.reset_round_multi(num_predators, num_prey, predator_cls=predator_cls or self.predator_cls,
                                                              prey_cls=prey_cls or self.prey_cls,
                                                              rng=rng)
                    # set greedy
                    for agent in predators + preys:
                        if isinstance(agent, QLearningAgent):
                            agent.epsilon = 0.02

                    step = 0
                    if visualizer:
                        visualizer.show_message(f"Round {r+1} (learned)")
                    while step < self.max_steps and (len(preys) > 0):
                        _, _ = self._step_and_learn(predators, preys, visualizer=visualizer)
                        step += 1
                        time.sleep(1.0 / max(1, self.fps))

                    if visualizer:
                        if len(preys) == 0:
                            visualizer.show_message("Predators caught all prey!")
                        else:
                            visualizer.show_message("Some prey survived the round!")

                return

        # Normal non-training visualization or text-only run
        for r in range(rounds):
            predators, preys = self.reset_round_multi(num_predators, num_prey, predator_cls=predator_cls or self.predator_cls,
                                                      prey_cls=prey_cls or self.prey_cls,
                                                      rng=rng)
            step = 0
            if visualizer:
                visualizer.show_message(f"Round {r+1}")
            # simple loop until all prey caught or steps exhausted
            while step < self.max_steps and len(preys) > 0:
                _, _ = self._step_and_learn(predators, preys, visualizer=visualizer)
                step += 1
                if visualizer:
                    time.sleep(1.0 / max(1, self.fps))

            # round ended: compute result
            if len(preys) == 0:
                result = "predator_wins"
                self.scoreboard["predator_wins"] += 1
            else:
                result = "prey_survived"
                self.scoreboard["prey_survived"] += 1

            if visualizer:
                if result == "predator_wins":
                    visualizer.show_message("Predators caught all prey!")
                else:
                    visualizer.show_message("Some prey survived the round!")
            else:
                print(f"Round {r+1}: {result} in {step} steps")

            # optional logging per non-training round
            if log_path:
                new_log = not os.path.exists(log_path)
                with open(log_path, "a", newline="") as log_f:
                    csvw = csv.writer(log_f)
                    if new_log:
                        csvw.writerow(["timestamp", "episode", "num_predators", "num_prey", "result", "steps"])
                    csvw.writerow([datetime.utcnow().isoformat(), r + 1, num_predators, num_prey, result, step])

        # after all rounds, optionally save Q-tables for learned agents
        if save_q_dir:
            os.makedirs(save_q_dir, exist_ok=True)
            pred_save = os.path.join(save_q_dir, "predator.npz")
            prey_save = os.path.join(save_q_dir, "prey.npz")
            # save first Q agent's table of each type (if exists)
            for p in predators:
                if isinstance(p, QLearningAgent):
                    try:
                        p.save(pred_save)
                    except Exception:
                        pass
                    break
            for q in preys:
                if isinstance(q, QLearningAgent):
                    try:
                        q.save(prey_save)
                    except Exception:
                        pass
                    break
