# S.O.S. — Team Contributions

## Team Members

| ID | Team Member | Personal Branch | Primary Responsibility |
|---|---|---|---|
| S01 | Menna Abdo | `menna-abdo` | Issue #1 — Environment & Foundation |
| S02 | Maryam | `maryam` | Issue #5 — Integration & Experiments |
| S03 | Mennatullah | `mennatullah` | Issue #3 — Q-Learning & Visualization |
| S04 | Menna Osama | `menna-osama` | Issue #4 — REINFORCE & Metrics |
| S05 | Catherine | `catherine` | Issue #2 — MDP & Policy Iteration |

## Contribution Log

| Date | Member | Activity Type | Task Description | Evidence / PR / Commit | Status |
|---|---|---|---|---|---|
| 2026-11-27 | Menna Abdo | Implementation | Repository structure, dependencies, testing infrastructure, and CI setup | `6f04bc9` | Completed |
| 2026-11-27 | Menna Abdo | Project Management | Personal branches, contribution workflow, and team organization | `141735a`, Issues #1–#5 | Completed |
| 2026-11-27 | Menna Abdo | Design | GridWorld map, game rules, environment flowchart, and state transition diagram | `2a097dc`, `04078ed`, `bd8d7fb` | Completed |
| 2026-11-27 | Menna Abdo | Documentation | Environment design specification and shared interfaces | `a1c2bba`, `fdb42bf` | Completed |
| 2026-11-27 | Menna Abdo | Implementation | Shared configuration and abstract agent interface | `66e7901`, `268b417` | Completed |
| 2026-11-27 | Menna Abdo | Implementation | Game map, state encoder, and core GridWorld environment | `0db52f4`, `7d1bb61`, `4e1bfab` | Completed |
| 2026-11-27 | Menna Abdo | Implementation / Testing | Map validation and BFS reachability verification | `c527055`, `644a9b5` | Completed |
| 2026-11-27 | Menna Abdo | Documentation | Environment pseudocode and shared technical contracts | `c91b332`, `c0ba054` | Completed |
| 2026-11-27 | Menna Abdo | Analysis / Testing | State-space analysis and verification of 312 reachable states | `7657bfe`, `197be1e` | Completed |
| 2026-11-27 | Menna Abdo | Implementation / Documentation | Standardized agent classes, training interfaces, and configuration | `51da815` | Completed |
| 2026-11-27 | Menna Abdo | Implementation / Documentation | Visualization and demonstration interfaces | `bfdac68` | Completed |
| 2026-11-27 | Menna Abdo | Documentation | Shared logging schemas and experiment result contracts | `7c062a1` | Completed |
| 2026-11-27 | Menna Abdo | Testing | Environment, state encoder, BaseAgent, and final validation tests — 84 tests passed | `4123602`, `7729ef9`, `0343c0d`, `197be1e` | Completed |
| 2026-11-27 | Menna Abdo | Project Management | Alignment of all five issues with mandatory shared contracts | Issues #1–#5 | Completed |
| — | Menna Abdo | Documentation / Presentation | Final report and presentation contributions | Issue #1 | Pending |
| — | Menna Osama | Research / Design | Studied policy-gradient methods and designed the tabular REINFORCE policy, Monte Carlo return calculation, and episode gradient update | [Issue #4](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/issues/4) · [REINFORCE](docs/algorithm_design.md#reinforce) | Completed |
| — | Menna Osama | Implementation | Implemented stable softmax and seeded stochastic action selection, discounted returns, gradient ascent, episode training and logging, and validated model persistence | [Issue #4](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/issues/4) · [REINFORCE agent](agents/reinforce.py) | Completed |
| — | Menna Osama | Implementation | Implemented shared reward, success, timing, learning-curve, convergence, and run aggregation metrics | [Issue #4](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/issues/4) · [Metrics module](evaluation/metrics.py) | Completed |
| — | Menna Osama | Testing / Validation | Added 153 REINFORCE and 191 metrics tests and corrected numerical and input validation issues. Verified 428 passing tests, including 84 existing foundation tests. | [Issue #4](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/issues/4) · [Agent tests](tests/test_reinforce.py) · [Metrics tests](tests/test_metrics.py) | Completed |
| — | Menna Osama | Analysis | Reviewed repository and integration readiness, verified per-seed compatibility with published Q-Learning logs, and identified the shared batch ID aggregation mismatch | [Issue #4](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/issues/4) · [Integration assumptions](docs/algorithm_design.md#integration-assumptions) | Completed |
| 2026-11-30 | Menna Osama | Documentation | Incorporated the REINFORCE methodology and evaluation metrics into the shared algorithm design, including equations, pseudocode, complexity, testing evidence, and integration assumptions. | [Issue #4](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/issues/4) · [REINFORCE](docs/algorithm_design.md#reinforce) · [Evaluation metrics](docs/algorithm_design.md#evaluation-metrics) | Completed |
| 2026-12-04 | Catherine | Design | Designed the explicit MDP model (`P[state][action]`), the handling of wall and terminal states, and the Policy Iteration procedure with iterative policy evaluation, greedy improvement, and smallest-action-ID tie-breaking | [Issue #2](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/issues/2) · [Policy Iteration](docs/algorithm_design.md#mdp-modeling-and-dynamic-programming-policy-iteration) | Completed |
| 2026-12-04 | Catherine | Implementation | Implemented the MDP builder and `PolicyIterationAgent` with iterative policy evaluation, policy improvement, shared training logs, action selection, and validated model persistence | [Issue #2](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/issues/2) · [MDP model](environment/mdp.py) · [Policy Iteration agent](agents/policy_iteration.py) | Completed |
| 2026-12-04 | Catherine | Testing / Validation | Added 54 tests (11 for the MDP model and 43 for the agent). Verified Policy Iteration against an independent value iteration and an exact linear solve; it converges in 6 iterations to a 12-step policy with a return of 121. | [Issue #2](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/issues/2) · [MDP tests](tests/test_mdp.py) · [Agent tests](tests/test_policy_iteration.py) | Completed |
| 2026-12-04 | Catherine | Documentation | Incorporated the MDP modeling and Policy Iteration methodology into the shared algorithm design, including equations, pseudocode, complexity, results, and convergence and optimal-policy figures | [Issue #2](https://github.com/MennaAbdoo/SOS-Self-Optimizing-Survival-Game/issues/2) · [Policy Iteration](docs/algorithm_design.md#mdp-modeling-and-dynamic-programming-policy-iteration) | Completed |
| — | Catherine | Documentation / Presentation | Final report section and presentation contributions | Issue #2 | Pending |

## Code Review Log

| Date | Pull Request | Author | Reviewer | Review Outcome |
|---|---|---|---|---|
| — | Foundation PR | Menna Abdo | Catherine | Pending |

## Participation Tracking

| Member | Design | Implementation | Testing | Analysis | Documentation | Presentation |
|---|---|---|---|---|---|---|
| Menna Abdo | Completed | Completed | Completed | In Progress | In Progress | Pending |
| Maryam | Pending | Pending | Pending | Pending | Pending | Pending |
| Mennatullah | Pending | Pending | Pending | Pending | Pending | Pending |
| Menna Osama | Completed | Completed | Completed | In Progress | In Progress | Pending |
| Catherine | Completed | Completed | Completed | Completed | In Progress | Pending |

## Contribution Guidelines

- Update this file whenever a task is completed.
- Include evidence through GitHub Issues, commits, or Pull Requests.
- Record testing and code review activities.
- Ensure every member participates in all required project phases.
- All members must understand the complete project before the final discussion.
