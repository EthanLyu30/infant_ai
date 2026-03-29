# Paper Results Snapshot

Date: 2026-03-28

## GridWorld 5-seed aggregate

Stage schedule: `[(0, 4), (1, 4), (2, 8), (5, 24)]`

| Variant | Avg Reward (mean+-std) | Success (mean+-std) | Steps (mean+-std) | Transfer (mean+-std) | Time ms (mean+-std) |
|---|---:|---:|---:|---:|---:|
| Full Model | 0.377+-0.338 | 60.0%+-12.2% | 1,213+-292 | 0.800+-0.623 | 507+-118 |
| Standard Curriculum | -0.742+-0.544 | 15.0%+-20.0% | 3,084+-228 | -0.650+-0.356 | 1,438+-202 |
| No Curriculum | -0.974+-0.339 | 5.0%+-10.0% | 4,471+-362 | -0.878+-0.279 | 1,498+-309 |
| No Object-Centric State | -1.400+-0.000 | 0.0%+-0.0% | 3,701+-154 | -1.283+-0.235 | 1,588+-347 |
| No Affordance Memory | 0.377+-0.338 | 60.0%+-12.2% | 1,213+-292 | 0.800+-0.623 | 351+-80 |
| DQN End-to-End Baseline | -1.400+-0.000 | 0.0%+-0.0% | 5,511+-36 | -1.400+-0.000 | 110,604+-2695 |

## CausalWorld smoke test

`causal_world` installed successfully on the local environment.

Two real tasks were created and stepped:

- `reaching`: observation shape `(37,)`, 8 steps executed, intervention applied, cumulative reward `158.078`
- `pushing`: observation shape `(56,)`, 8 steps executed, intervention applied, cumulative reward `2.684`

This confirms the current adapter can import CausalWorld, instantiate the environment, reset, step, and call `do_intervention(...)` on both phases.

## Stage-4 contact benchmark (5 seeds)

Stage schedule: `[(4, 24)]`

| Variant | Avg Reward (mean+-std) | Success (mean+-std) | Steps (mean+-std) | Transfer (mean+-std) | Time ms (mean+-std) |
|---|---:|---:|---:|---:|---:|
| Full Model | 1.060+-0.000 | 100.0%+-0.0% | 111+-4 | 1.060+-0.000 | 29+-4 |
| No Affordance Memory | -0.400+-0.000 | 0.0%+-0.0% | 882+-27 | -0.400+-0.000 | 199+-52 |
| No Object-Centric State | -0.400+-0.000 | 0.0%+-0.0% | 938+-13 | -0.400+-0.000 | 247+-119 |

This auxiliary benchmark isolates the local contact policy. It provides clean evidence that the affordance-memory path matters on a task that truly depends on learned `front object -> push` behavior.
