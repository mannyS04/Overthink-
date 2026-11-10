# When Does Planning Pay Off? Battery-Limited Exploration with a Planetary Rover

**Team members**  
Zhen Tao Pan and Maanveer Singh

## Problem Statement and Project Goal

Planning ahead can help an autonomous agent choose a better route, but the computation uses resources the agent could spend carrying out its mission. Our research question is:

**When does spending more battery on planning improve a rover’s total mission score enough to justify the energy it uses?**

We will study this question in a simulated planetary rover mission. The rover starts in an unexplored region with a limited battery and must collect as many science samples as it can while avoiding hazards. Its camera reveals only nearby terrain and samples, so it has to decide where to explore based on what it has seen. Movement and planning draw from the same battery. A larger planning budget may help the rover find a better route, while leaving it with less energy to drive that route.

## Course Topics and Technical Approach

We will use Bayesian reasoning, Monte Carlo Tree Search (MCTS), and a partially observable Markov decision process (POMDP). The full state includes the terrain, sample locations, rover position, and remaining battery. The rover knows its position and battery level and observes cells within a fixed camera radius. It remembers the terrain and sample locations it has already observed.

The rover starts with a prior based on the map-generation rules. On maps with scattered samples, each eligible cell is initially equally likely to contain a sample. On maps with clustered samples, seeing one sample can raise the estimated probability of finding others nearby. As the rover moves, it uses observations of rocks, sand traps, samples, and empty cells to update its belief about the parts of the map it has yet to explore.

Before each move, MCTS samples plausible worlds consistent with the rover’s observations and simulates possible routes. Simulated decisions use the same limited view as the real rover. The planner estimates how much score each first move could earn through later actions, given the energy available after planning. We set a fixed cost per simulation and vary the number of simulations across agents. The rover executes one move, observes its surroundings, and repeats the process until it collects every sample or can no longer afford a move.

## Architecture Design

- **Environment simulator.** Stores the full map, applies movement and hazard rules, and reveals cells within the camera radius.
- **Belief tracker.** Records explored cells and collected samples, then uses the latest observations to update the rover’s belief about unseen cells.
- **Decision module.** Uses the rover’s belief and remaining battery to select a move through a greedy rule or MCTS.
- **Battery and score tracker.** Deducts movement and planning energy from one battery and records points from samples and penalties from sand traps.

## Dataset

We will generate two-dimensional grid maps, each with a starting cell and multiple hidden science samples. Each sample is worth ten points and is collected automatically when the rover enters its cell. The camera reports nearby cells accurately, and the terrain stays fixed during each trial. An attempted move costs one energy unit, including a move blocked by a rock. Entering a sand trap deducts a fixed score penalty. Each MCTS simulation draws a configurable fraction of an energy unit from the same battery.

We will use four map families: open plains, canyons, targets guarded by crater terrain, and layouts with decoy sand rings. We will also test scattered and clustered samples with the same total sample count when comparing those placement conditions. The starting battery is the number of traversable cells multiplied by a budget factor. A smaller factor gives the rover less energy relative to map size.

We will use separate development and test maps. To help interpret the results, we will record how much obstacles lengthen routes, how the greedy agent scores, and how many hazards lie along reference routes. These measurements are for analysis.

## Baselines and Evaluation Plan

Our greedy baseline heads toward the nearest reachable sample it knows about. When it has no known sample to pursue, it heads toward the nearest reachable edge of explored terrain. It updates its beliefs from the same observations as the MCTS agents. We will compare it with small, medium, and large fixed MCTS budgets. If time permits, we will add a limited-depth lookahead baseline to see whether a short search captures most of the benefit.

We will test each agent on the same maps, starting positions, sample placements, and battery settings. The primary metric is **final mission score**, calculated as points from collected samples minus sand-trap penalties. We will also record samples collected, hazards encountered, and battery spent on movement and planning. We will repeat trials and report average scores and variability across maps.

We will compare results across map families and vary the cost per simulation and the starting battery budget. This will help us identify conditions where extra planning improves the score, yields smaller gains as the budget grows, or lowers the score by using energy that could have been spent driving.

## Related Work

- [Budd, Lacerda, and Hawes, *Stop! Planner Time: Metareasoning for Probabilistic Planning Using Learned Performance Profiles*](https://ojs.aaai.org/index.php/AAAI/article/view/29983). Studies when an agent should continue planning and when it should begin executing.
- [Sung et al., *Effort Allocation for Deadline-Aware Task and Motion Planning: A Metareasoning Approach*](https://arxiv.org/abs/2410.05828). Studies how to allocate computation when planning and execution must fit within a shared deadline and compares MCTS with cheaper methods.
- [Silver and Veness, *Monte-Carlo Planning in Large POMDPs*](https://proceedings.neurips.cc/paper/2010/hash/edfbe1afcf9246bb0d40eb4d8027d90f-Abstract.html). Introduces a Monte Carlo planning method for partially observable environments and evaluates it on RockSample, a simulated rover sampling task.

## Risks

- **Simple maps.** Greedy navigation may work well when the next move is clear. Comparing it across map families will help us identify where lookahead adds value.
- **Planning overhead.** A larger budget may improve route choices while leaving too little energy to act on them. We will track movement and planning energy separately to understand this tradeoff.
- **Cost assumptions.** The relative price of a simulation and a move could change which agent performs best. We will test several prices and battery levels.

## Timeline and Final Demo

- **Weeks 1–4.** Build the grid environment, camera, belief tracker, and battery model. Implement greedy navigation and MCTS.
- **Weeks 5–6.** Run repeated experiments across maps, battery levels, and planning costs.
- **Weeks 7–8.** Analyze the results and complete the report and demo.

The demo will show greedy and MCTS rovers starting on the same map with the same battery. As they explore, it will display the terrain each rover has discovered, the samples it has collected, its score, and its energy spent on driving versus planning. We will use the experimental results to explain which decisions improved with more planning and how much energy those improvements cost.

## Team Member Roles

- **Zhen Tao Pan.** Implement the belief tracker and greedy baseline, then analyze how local observations and sample placement affect exploration.
- **Maanveer Singh.** Implement MCTS and planning-energy accounting, then test the effect of different simulation budgets.
- **Both.** Define the POMDP and its actions, observations, and rewards. Share responsibility for map generation, the demo, experiments, data analysis, and report writing.
