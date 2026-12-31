# HandsOn leaderboard

[Interactive leaderboard](https://llltttwww.github.io/HandsOn-website/leaderboard.html) | [Machine-readable table](results/leaderboard.json)

> **HandsOn version** identifies the evaluator used for each score. **v1.0** groups historical results from before the seven task changes in [v1.1](releases/v1.1.md). [v1.2](releases/v1.2.md) corrects the T17 instructions and adds Comb03 lid contact sensing. All original scores and ranks are preserved. For a controlled comparison, use the same evaluator commit for both policies.

The single leaderboard reports native task success on Core-50, Transfer-16 and all 66 tasks. Overall is the task-macro mean across the full catalog: `(50 x Core + 16 x Transfer) / 66`. Each model has equal planned trials per task within its own evaluation, so this also equals its pooled success rate where all outcomes are available. Higher is better.

<!-- leaderboard-table:begin -->
| Rank | Model | HandsOn version | Core-50 | Transfer-16 | Overall | Evaluated by |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | [Gamma-Brain v1.0](../leaderboard/submissions/20261229_gamma-robotics-teleai_gamma-brain) | v1.1 | 53.3% | 1.8% | 40.8% | Gamma Robotics & TeleAI |
| 2 | [CF-WAM 2.0 Preview 2.0.0](../leaderboard/submissions/20261226_yinwang-pai-x_cf-wam-2.0-preview) | v1.0 | 51.1% | 1.5% | 39.1% | Yinwang PAI-X team |
| 3 | [WAX](../leaderboard/submissions/20261224_horizon-robotics_wax) | v1.0 | 49.9% | 1.4% | 38.1% | Horizon Robotics |
| 4 | [TouchWAM-preview](../leaderboard/submissions/20261206_phanes-ai_touchwam-preview) | v1.0 | 43.0% | 1.1% | 32.9% | PHANES AI |
| 5 | [HWM-0](../leaderboard/submissions/20261229_horizon-robotics_hwm-0) | v1.0 | 43.0% | 0.8% | 32.7% | Horizon Robotics |
| 6 | [FluxVLA-WAM v1.0](../leaderboard/submissions/20261208_fluxvla_fluxvla-wam) | v1.0 | 39.3% | 0.4% | 29.9% | FluxVLA |
| 7 | [GigaWorld-Policy-0.6](../leaderboard/submissions/20261204_gigaai_gigaworld-policy-0.6) | v1.0 | 30.8% | 0.5% | 23.4% | GigaAI Team |
| 8 | OpenWAM | v1.0 | 29.1% | 0.4% | 22.1% | HandsOn team |
| 9 | FastWAM | v1.0 | 26.4% | 0.0% | 20.0% | HandsOn team |
| 10 | pi0.5 | v1.0 | 24.9% | 0.1% | 18.9% | HandsOn team |
| 11 | [GPT-6.3 Astra (`move_eef`)](gpt63-astra-results.md) | v1.0 | 18.8% | 10.0% | 16.7% | HandsOn team |
| 12 | DM0.5 | v1.0 | 21.4% | 0.9% | 16.4% | HandsOn team |
| 13 | LingBot-VLA | v1.0 | 19.7% | 0.0% | 14.9% | HandsOn team |
| 14 | HY-Embodied | v1.0 | 18.9% | 0.0% | 14.3% | HandsOn team |
| 15 | Motus | v1.0 | 18.1% | 0.1% | 13.7% | HandsOn team |
| 16 | Spatial Forcing | v1.0 | 12.4% | 0.1% | 9.4% | HandsOn team |
| 17 | [GPT-6.2 Astra (`move_eef`)](gpt62-astra-results.md) | v1.0 | 9.2% | 3.1% | 7.7% | HandsOn team |
| 18= | [Fable 5.2 (`move_eef`)](fable52-results.md) | v1.0 | 5.2% | 1.9% | 4.4% | HandsOn team |
| 18= | [GPT-6 (`move_eef`)](gpt6-results.md) | v1.0 | 5.2% | 1.9% | 4.4% | HandsOn team |
| - | DP (single-task) | v1.0 | 9.7% | not evaluated | not ranked | HandsOn team |
<!-- leaderboard-table:end -->

The eight trained-model Overall entries are **derived from the manuscript's suite rates rounded to one decimal place**; they are not an additional 66-task evaluation. Core uses 100 planned trials per task and Transfer uses 50, subject to the manuscript's valid-reset caveats. DP is a separate Core-only reference and has no 66-task rank.

Zero-shot controllers cover ten fixed trials per task; each linked results page states its interaction budget. Observation, control interface, interaction budgets and sample counts differ across methods, so ranks describe published outcomes under each declared protocol rather than a controlled head-to-head comparison.

See the [paper](https://arxiv.org/abs/2610.26765) and the trial results for [GPT-6](results/gpt6-results-20261019.json), [GPT-6.2 Astra](results/gpt62-astra-call100.json), [GPT-6.3 Astra](results/gpt63-astra-call100.json) and [Fable 5.2](results/fable52-call100.json). The machine-readable table records each model's protocol.

## Submit results

The leaderboard accepts submissions from other teams. Run the
`handson-eval-v1.2` protocol with `python -m handson.evaluation.suite`, then open
a pull request that adds `leaderboard/submissions/<id>/`. CI checks every
planned trial, the skipped candidates, the recomputed scores and the evaluator
commits.

For Multi-task and Zero-shot agents, use a shared prompt and reusable skills.
The agent may plan and adapt within each episode. Prewritten solutions for
individual tasks are prohibited, including collections embedded in a single
prompt. See the [agent rules](../leaderboard/README.md#agent-rules) for
object priors, memory and disclosure requirements.

Camera-frame policies may use fixed public calibration or estimate camera
poses from permitted observations. Even for coordinate conversion alone,
the policy and its adapters must not obtain the actual per-episode extrinsics
from the simulator, evaluator files or metadata. See the
[camera calibration rules](../leaderboard/README.md#camera-calibration).

The *Evaluated by* column names who produced each score:
- **HandsOn team**: evaluated by the maintainers.
- **A submitting team** (for example, GigaAI Team): run by the authors with the
  released evaluator, checked by CI and reviewed by the maintainers. Listed
  systems release code, weights and a technical report. They are ranked with
  the other entries; a starred entry carries a maintainer note.

See the [submission guide](../leaderboard/README.md) for tracks, rules and commands.
