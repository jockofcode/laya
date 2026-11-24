"""Writes test/snake_test.rb.expected from laya-coreml's own snake game.py / ui.py."""
import json
from laya_coreml.snake.game import SnakeGame, hamiltonian_cycle
from laya_coreml.snake.ui import compose

print('"' + " ".join(f"{x},{y}" for x, y in hamiltonian_cycle(5, 4)) + '"')
for w, h, seed, length in ((24, 16, 7, 6), (8, 6, 3, 4), (6, 5, 11, 3)):
    g = SnakeGame(w, h, seed, length)
    steps = 0
    while g.alive and not g.won and steps < 2000:
        moves = g.moves()
        if steps % 37 == 0:
            reach, space = g.food_reachability()
            print(f"{steps} {str(reach).lower()} {space} " + " ".join(
                f"{m.direction}:{str(m.legal).lower()}:{str(m.safe).lower()}:{m.advance}:{str(m.eats).lower()}:{m.reason}"
                for m in moves))
        best = None
        for m in moves:
            if m.safe and (best is None or m.advance > best.advance):
                best = m
        g.step(best.direction)
        assert g.cycle_order_valid()
        steps += 1
    print(json.dumps(g.snapshot()))
g = SnakeGame(6, 4, 1, 2)
g.step("RIGHT")
print(json.dumps(g.snapshot()))
g.step("LEFT")
print(json.dumps(g.snapshot()))

g = SnakeGame(24, 16, 7, 6)
for _ in range(5):
    g.step(max((m for m in g.moves() if m.safe), key=lambda m: m.advance).direction)
d = {"probabilities": {"UP": 0.125, "DOWN": 0.5, "LEFT": 0.25, "RIGHT": 0.125}, "proposed": "DOWN",
     "executed": "LEFT", "intervened": True, "dead_end_risk": 0.375, "food_reachable": 0.875,
     "inference_ms": 9.25, "output_tokens": 0}
stats = {"hardware": "M4", "engine": "CPU+ANE · FP16", "guarded": True, "interventions": 3, "best": 12,
         "round": 2, "elapsed": 75.5, "steps_per_second": 11.75}
c = compose(g.snapshot(), d, stats)
# This port titles its panel "Laya Spinel" where laya-coreml says "Laya Core ML".
print("\n".join("".join(r).rstrip() for r in c.chars).replace("Laya Core ML", "Laya Spinel"))
