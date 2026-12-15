# Rover experiment results

**[Start with the 100-map evaluation](week3-expanded-100/summary.md)** for mean scores, paired comparisons and 95% confidence intervals. The [project README](../README.md#run-a-mission) explains how to replay a mission.

## Final evaluation

| Question | Charts | Data |
| --- | --- | --- |
| When does planning pay off? | [Mission score](week3-expanded-100/plots/mission_score.png) | [All episodes](week3-expanded-100/episodes.csv) |
| How much battery remains for driving? | [Battery use](week3-expanded-100/plots/battery_breakdown.png) | [Policy averages](week3-expanded-100/summary.json) |
| Does learning terrain rates help? | [Belief comparison](week3-expanded-100/plots/belief_ablation.png) | [Paired score differences](week3-expanded-100/paired_score_differences.csv) |

The [100-map archive](week3-expanded-100/) contains 14,000 records. Five navigation policies account for 10,000 records across four prices and five planner seeds per map. Two belief variants add 4,000. Greedy reuses one deterministic trajectory per map. Each [compressed replay log](week3-expanded-100/runs/34818e50e8adae2f/) covers one map.

## Earlier runs

- [Original 25-map evaluation](week3/summary.md) — These maps are included in the final 100. The [75 additional maps](week3-expanded-100/fresh_paired_score_differences.csv) provide a separate check.
- [Development results](../calibration/development_summary.json) — We chose the [stopping threshold and fixed baselines](../calibration/frozen_settings.json) on 15 separate maps. The [calibration logs](development/) contain the individual runs.
