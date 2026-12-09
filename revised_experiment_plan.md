# When Does Planning Pay Off? Resource-Coupled POMDPs in Battery-Limited Exploration

## 1. Research question

**When does spending more battery on planning improve a rover’s route enough to justify the moves it gives up?** Driving and Monte Carlo simulations draw from the same 100-unit battery. The outcome is final mission score. A simulation spends battery. Its effect on score depends on which samples the rover collects and which hazards it enters.

Compare greedy navigation (zero simulations), fixed budgets of 20, 60, and 200 simulations, and adaptive stopping based on the estimated value of information (VOI). All policies drive greedily to the nearest reachable known uncollected sample. The Monte Carlo planners compare frontier waypoints only when no such sample is reachable and at least two reachable frontiers remain. They use the same rollout procedure and batch allocation rule. A flat-belief comparison tests the contribution of learning separate sample rates for different terrain types.

## 2. Rover, map, and mission budget

The environment is a mixed-observability Markov decision process (MOMDP). The rover knows its position, remaining battery, terrain map, and observation history. Sample and hazard locations outside its camera history are hidden. The rover also has to infer which terrain types are rich in samples.

| Mission setting | Rule |
| --- | --- |
| Map | Drive one cell at a time on a 25 × 25 grid with four-neighbor movement. All cells are traversable. |
| Terrain | Generate four contiguous regions from each map seed. Rocky, Crater, Basin, and Flat are visible across the map at mission start. |
| Hazards | Place rough rocks or sand traps first, at a fixed low rate shared across maps. Exclude the starting cell. Entering a hazard costs 2 score points on every visit. |
| Samples | Assign one rich rate (0.25), one moderate rate (0.05), and two sparse rates (0.01) to terrain types by seeded permutation. On safe cells, draw sample presence independently given the terrain rate. Collecting a sample pays 10 points once. |
| Camera | Take an exact reading at mission start and after each move. Reveal cells within Manhattan distance 2 and remember them permanently. |
| Battery | Start with 100 units. Each move costs 1 unit, including moves onto hazards. Each completed simulation costs $c$ units. Camera readings and belief updates are free. |

The radius-2 camera can see at most 13 cells at the start. A one-cell move can reveal at most five more. Even if the rover spends its entire battery on 100 moves, it can see at most $13 + 5(100) = 513$ of the 625 cells (82.1%). **At least 112 cells remain unseen.** Edges, turns, revisits, and planning can reduce coverage further. Seeing a sample only makes it a possible target. The rover must enter its cell to earn the points.

Use 15 development maps and 100 held-out maps. Keep the true map inside the simulator. All policies receive the same starting conditions and observation rules.

## 3. Belief and navigation

### Terrain sample rates

For each terrain type $z$, start with $\theta_z \sim \mathrm{Beta}(1,1)$. Here $\theta_z$ is the probability that a **safe** cell of type $z$ contains a sample. On the first observation of each safe cell, increment $\alpha_z$ for a sample or $\beta_z$ for an empty cell. Skip hazards. Use the original sample observation even if the rover collects the sample. Observing the cell again adds no evidence.

The predictive sample probability on a safe cell is $\alpha_z / (\alpha_z + \beta_z)$. The independent Beta beliefs approximate the map generator. The generator has exactly one rich terrain, so learning which terrain is rich also gives information about the other three. The rover’s model learns each rate from its own terrain observations. The flat-belief variant pools all safe-cell observations into one Beta distribution.

Camera observations leave the sample rates uncertain. Each newly observed safe cell gives one binary result. A Beta belief needs two counts per terrain and one count update per observation. It gives the planner a distribution of plausible rates to use in rollouts. Independent beliefs let the rover learn without knowing the generator’s exact rates or how it assigns them to terrains.

### Candidate waypoints and paths

1. Identify known frontier cells with at least one unseen four-neighbor. Assign each to a compass sector relative to the rover using the larger absolute row or column displacement. Use the row direction on an exact diagonal.
2. Keep the reachable frontier with the lowest path cost in each sector. Keep up to four reachable known uncollected samples with the lowest path costs. A path is reachable when its driving steps fit the remaining battery at the decision point.
3. Combine the two sets. Count a cell that appears in both once and treat it as a sample target. Break equal path costs by row, then column.

This gives at most eight route choices. Up to four frontier choices remain when no known uncollected sample is reachable. With four frontier choices, the first batch gives each choice five visits.

Use A* with a routing weight of 1 for a normal step and 3 for entry onto a known hazard. This weight guides route choice. The battery ledger charges one unit for either step. Plan from the rover’s current observations. The greedy policy picks the nearest candidate sample by path cost. When no sample is available, it picks the nearest frontier waypoint.

### Movement and replanning

Commit to the path to the chosen waypoint. After each move, charge the battery, apply the cell reward or penalty, reveal the camera footprint, and update the belief. Make another route decision on arrival, when a newly observed hazard lies on the remaining path, or when the rover sees a new sample while driving toward a frontier. End the mission when the battery falls below one unit or there are no reachable candidates. Use the same triggers for every policy and in simulated routes.

## 4. One-ply Monte Carlo rollout planning

If any known uncollected sample is reachable, drive to the nearest one by path cost and spend zero simulations. When no such sample is reachable, consider Monte Carlo planning only if at least two frontier candidates are reachable. The planner compares candidates for the **next frontier waypoint** and follows the greedy policy at every later decision in a rollout.

1. Copy the observed map, collection history, and belief at the decision point. For each terrain type, draw one sample rate from its Beta belief. Draw unseen hazards using the generator’s hazard rate. Draw samples only on the remaining safe cells using the sampled terrain rate. The flat-belief variant draws one rate for all safe cells.
2. Drive toward the candidate in this imagined world. Give the simulated rover only the observations its camera would reveal. Count the mission points it earns over at most 20 driving steps, subject to its simulated battery and the usual termination rules.
3. Record the return for that candidate. Keep its visit count $n_a$, mean return $\hat{\mu}_a$, and sample variance $s_a^2$ across batches at this decision. Charge the real battery once for each simulation. Simulated driving uses only simulated battery.

The rollout horizon is 20 driving moves. Those moves cost one-fifth of the starting battery. The horizon gives the rover time to reach a nearby frontier and collect samples in the surrounding area. It also limits how far the estimate depends on uncertain predictions about unseen terrain contents. Keep 20 moves for the main experiment. Compare 10 and 40 moves on development maps only if rollout traces suggest that 20 moves consistently miss local rewards or rely too much on predictions about unseen cells.

### First batch and affordability

A sole frontier candidate requires zero simulations. When the frontier gate permits planning, the planners may buy a batch only if $B_t \ge 1 + 20c$. This reserves one real move and applies even when buying the final batch. When the first batch is unaffordable, use greedy. When a later batch is unaffordable, commit to the candidate with the highest mean return so far.

Distribute the first 20 simulations in round-robin order across the reachable frontier candidates. Use row and column order for reproducible ties. Use only complete batches. Fixed budgets of **20, 60, and 200** allow one, three, and ten batches respectively. Sixty is the multiple of 20 closest to the geometric midpoint of 20 and 200.

### Value of another batch

After the first batch, estimate the improvement from spending all $m=20$ new simulations on one candidate $a$. Let $a^*$ and $a_2$ be the candidates with the highest and second-highest mean returns. Define the gap to the decision boundary and the estimated variance reduction as

$$
\Delta_a =
\begin{cases}
\hat{\mu}_{a^*}-\hat{\mu}_{a_2} & a=a^*,\\
\hat{\mu}_{a^*}-\hat{\mu}_a & a\ne a^*,
\end{cases}
\qquad
\tau_a^2 = \frac{m s_a^2}{n_a(n_a+m)}.
$$

With $\phi$ and $\Phi$ denoting the standard normal density and cumulative distribution, use the following one-batch approximation when $\tau_a>0$.

$$
\mathrm{VOI}(a) =
\tau_a \phi(\Delta_a/\tau_a) -
\Delta_a \Phi(-\Delta_a/\tau_a).
$$

Set $\mathrm{VOI}(a)=0$ when $s_a^2=0$. Each waypoint is one option at the root. After the first batch, each additional batch updates the return estimate for one option. This follows the single-option focus of blinkered VOI. The formula above uses a normal approximation for the value of one additional batch. [Hay et al., *Selecting Computations* (2012)](https://aima.cs.berkeley.edu/~russell/papers/uai12-meta.pdf)

Both fixed and adaptive planners allocate every additional batch to the candidate with the highest VOI. The fixed planner buys affordable batches until its cap. The adaptive planner buys an affordable batch only while

$$
\max_a \mathrm{VOI}(a) > \lambda(20c).
$$

It stops at equality and caps the decision at 200 simulations. At $c=0$, a positive estimated gain justifies another batch, and an all-zero estimate stops the search. On stopping, commit to the candidate with the highest mean return. Record how often the first batch gives zero variance for every candidate.

The fixed and adaptive planners use the same frontier gate, rollout procedure, and batch allocation rule. Their comparison tests whether using estimated VOI to stop planning improves the real mission score when planning and driving draw from the same battery.

## 5. Evaluation

### Development and held-out comparisons

Run each policy at $c \in \{0, 0.005, 0.01, 0.025\}$. At these prices, 200 simulations cost the equivalent of 0, 1, 2, or 5 driving moves.

Pair development map seeds 0–14 with planner seeds 0–4 for each configuration.

- **Tune one adaptive threshold.** Sweep $\lambda \in \{0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0\}$ on the 15 development maps. The original sweep selected 8.0 at the top of its range. The two larger values check whether a stricter stopping rule helps. Select the value with the highest mean final score, weighting the three positive prices equally. Freeze it across all held-out prices. The units of $\lambda$ are mission points per battery unit. It estimates the value of the driving opportunity lost to planning. At zero price, $\lambda$ has no effect.
- **Choose the fixed comparator by price.** On development maps, select the highest-scoring fixed budget separately at each price. Freeze these four choices before testing. Report all three fixed budgets alongside greedy and adaptive stopping.
- **Pair held-out runs.** Use map seeds 100000–100099 and planner seeds 0–4 at every price. Keep the test maps disjoint from the development maps. Use the frozen threshold of 16. Compare Adaptive with Fixed-200 at zero price and Fixed-20 at each positive price. Greedy is deterministic, so its five seed entries share one trajectory.
- **Report paired score differences.** Use the 100-map results as the primary evaluation. Subtract the selected fixed policy’s score from Adaptive’s score within each pair. Average the seed differences within each map. Compute 95% bootstrap intervals by resampling whole maps. Report a replication check on seeds 100025–100099, which were added after the initial 25-map analysis. Keep the initial results available for comparison.
- **Test the terrain belief.** At each price, compare the terrain-aware and flat-belief planners at the same development-selected fixed budget. Give them the same observations, candidate rules, and simulation price.
- **Test the use of uncertainty in rollouts.** At the same fixed budget, compare the terrain-aware planner with a variant that uses each terrain rate’s posterior mean at the start of each rollout. The variant still updates the same terrain beliefs after real observations and samples the contents of hidden cells in simulated maps. Pair the same maps, planner seeds, and prices. This adds 2,000 mission records.
- **Report resource use.** Show mission score by price and budget, driving and planning battery, samples collected, hazard entries, fraction of the map observed, and number of route decisions. Report the mean number of decisions per episode that bought at least one batch. Report the number of candidates, the distribution of simulations per decision, and how often 20 or 200 simulations were affordable. Relate simulation counts to the first batch’s mean-return gap and variance. Measure the shape of the score curve from the trials.

### Decision-flip audit

Save decision points from the greedy rover’s held-out trajectories. This gives all planners the same starting states across prices. At each price, include decisions with no reachable known uncollected sample, at least two reachable frontier candidates, and enough battery for 200 simulations plus one move. Report how many decisions qualify. The audit describes decisions encountered by greedy.

1. Restore the saved state. Record the waypoint selected after the first 20 simulations. Continue the same simulation sequence to 200 and record the second choice.
2. Fork the original mission at the saved state. Charge $20c$ in one branch and $200c$ in the other. Execute each branch’s recorded waypoint on the same true map. Use greedy at every subsequent decision.
3. Record **whether the waypoint changed** and **the signed difference in final score** (200 minus 20). Report gains, ties, and losses for both changed and unchanged choices. At zero price, an unchanged choice with deterministic continuation must give identical scores.
4. Apply the frozen adaptive stopping rule to the same sequence. Compare the number of simulations it buys on states with and without a flip. Include a single-map trace showing the observed choices, planning costs, and score outcomes.

## 6. Implementation roadmap and demo

| Stage | Deliverable and check |
| --- | --- |
| Week 1 · Simulator and belief | Implement generation, camera observations, belief updates, pathfinding, frontier sectors, and greedy navigation. Verify the 13-cell interior footprint and five-cell gain on a straight interior step. Verify hazard exclusion, sample collection once, and one belief update per safe cell. |
| Week 2 · Planners and calibration | Implement the common rollout procedure, frontier gate, and batch rules. Test zero simulations for a reachable known sample, duplicate candidates, at least two visits per candidate, zero variance, threshold equality, exact batch affordability, and the one-move reserve. Check that a simulated rover cannot inspect unseen cells. Tune and freeze the development choices. |
| Week 3 · Evaluation and replay | Run paired missions on 100 held-out maps. Verify the battery ledger and that fixed and adaptive planners given the same seed make identical allocations until one stops. Reproduce the saved 20-simulation choice from the 200-simulation trace. Generate the score, resource, and decision plots. |
| Week 4 · Interactive demo | Show Fixed-200 and Adaptive side by side in Development mode. Display the terrain sample beliefs, battery spent driving and planning, and estimated batch VOI. Use the saved 100-map evaluation as the default archive for held-out replay. |
| Week 4 · Presentation | Show 100-map mean mission scores for the navigation policies and belief variants. Show the driving and planning battery split by price. Report the paired Adaptive comparison with 95% intervals across the 100 held-out maps. Use a recorded mission for the live replay. |

Stretch goals are a rule that can skip the first batch on an obvious frontier choice and a separate RockSample comparison with AdaOPS. If run, give both methods the same benchmark instances and online planning time per decision. Report its results separately from the shared-battery experiment.
