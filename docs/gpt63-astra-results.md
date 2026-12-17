# GPT-6.3 Astra with `move_eef`

The HandsOn team evaluated `gpt-6.3-astra` at `medium` reasoning effort without benchmark demonstrations or finetuning. The model succeeded at least once on 26 of 66 tasks. Each task has ten fixed trials, so the overall success rate equals the average of the 66 task success rates.

| Suite | Successes / trials | Success | Stopped at 100 calls |
| --- | ---: | ---: | ---: |
| Core-50 | 94 / 500 | 18.80% | 171 |
| Transfer-16 | 16 / 160 | 10.00% | 59 |
| All 66 | **110 / 660** | **16.67%** | **230** |

## Protocol

The model receives three RGB views, measured robot state, the task instruction, static task guidance and execution feedback. The controller retains compact feedback and the two most recent image turns. The `move_eef` function specifies palm poses and up to 40 finger joint targets. The native executor runs at 30 Hz. Simulation pauses while the controller waits for the model.

Each trial has a 100-call budget. Interrupted requests with uncertain billing retain their budget charge, and any retry uses another call. A trial that exhausts its budget without success counts as unsuccessful. Open Latched Door uses the declared instruction and source waiver. Lift Carton requires support, lift and hold. The evaluator records the force magnitude without applying the 12 N threshold.

Trials without a scorable result were rerun with the original seed and settings. The audit covers the first validated outcome for each of the 660 fixed trials and all 1,980 videos across the three views. The downloadable file includes task totals, trial outcomes, control step counts and SHA-256 hashes for the individual results.

[Task and trial results](results/gpt63-astra-call100.json) · [Unified leaderboard](leaderboard.md)
