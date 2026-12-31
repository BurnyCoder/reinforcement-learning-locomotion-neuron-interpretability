<!-- run-record -->
# Activity between sampled frames

[Interpretation](learnings.md) · [Audit](../../reviews/29-constant-responses.md) · [Per-neuron observations](../../../results/activity-sampling/) · [Reproduction](../../../docs/activity-sampling.md)

99 Ant neurons stayed constant in the discovery sample. 10 changed between sampled frames on those same trips. On new test trips we saw 7 change in the sample and 12 in the full recordings. Across discovery, validation and test, 16 distinct neurons changed from their sampled value.

Start with the neurons whose sampled discovery responses were exactly constant. Count how many ever differed from that value in each recording. The test sample is a subset of the full test. The last column counts distinct units across all three full splits.

| Actor | Constant | Discovery | Validation | Test sample | Full test | Any |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ant | 99 | 10 | 6 | 7 | 12 | 16 |
| Car ARS | 0 | 0 | 0 | 0 | 0 | 0 |
| Car PPO | 0 | 0 | 0 | 0 | 0 | 0 |
| PointMass | 221 | 0 | 0 | 0 | 0 | 0 |
| Swimmer | 0 | 0 | 0 | 0 | 0 | 0 |
| Hopper | 100 | 4 | 4 | 0 | 4 | 4 |
| Walker | 0 | 0 | 0 | 0 | 0 | 0 |

Each cell below gives sampled observations / all recorded observations. Trips ending at reset contribute their initial observation. Long trips contribute more to these counts.

| Actor | Discovery | Validation | Test |
| --- | ---: | ---: | ---: |
| Ant | 7,470 / 16,616 | 3,717 / 9,922 | 7,466 / 13,149 |
| Car ARS | 8,192 / 62,336 | 4,096 / 31,983 | 8,192 / 61,981 |
| Car PPO | 8,192 / 77,511 | 4,096 / 38,060 | 8,192 / 76,906 |
| PointMass | 8,192 / 256,000 | 4,096 / 128,000 | 8,192 / 256,000 |
| Swimmer | 8,192 / 256,000 | 4,096 / 128,000 | 8,192 / 256,000 |
| Hopper | 8,192 / 256,000 | 4,096 / 128,000 | 8,192 / 256,000 |
| Walker | 8,192 / 309,133 | 4,096 / 154,740 | 8,192 / 309,351 |

This retrospective check leaves every original score and exclusion in place. A quiet sample cannot establish inactivity on other inputs. A single departure does not show that the neuron controls movement.

## When did the grid miss activity?

The first two columns count changes from the discovery reference across all frames and neurons, then only between the first two sampled frames on each trip. The remaining columns count neuron and trip pairs. Each pair counts once if any change was detected. Rows with no departures are omitted.

| Split | Changes | First gap | Full | Grid | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ant discovery | 35 | 6 | 14 | 0 | 3.00 |
| Ant validation | 4819 | 22 | 18 | 11 | 11.55 |
| Ant test | 62 | 0 | 26 | 19 | 15.77 |
| Hopper discovery | 9024 | 4416 | 958 | 0 | 229.81 |
| Hopper validation | 4502 | 2197 | 474 | 0 | 114.65 |
| Hopper test | 9009 | 4413 | 955 | 0 | 229.47 |

Random is the expected count under uniform sampling without replacement from the interior of each saved trip, keeping both endpoints and the original budget. For M interior frames, d changes and k draws, the probability of missing every change is C(M−d, k) divided by C(M, k) unless an endpoint already shows a change. C counts subsets. The original grid necessarily misses these neurons on discovery by selection. Random timing can miss changes that the grid captured on new trips.

Hopper neuron L1 U172 had a positive response on every one of 640 recorded discovery, validation and test trips. Across all trips, positive responses occurred only within the range of decision indices 6 to 12. The sample went straight from index 0 to 32, so every recorded example sent to Qwen showed zero.

![Hopper on held-out trips. Each bar counts active trips at one decision. The last column counts later active frames.](../../../docs/hopper-activity.svg)

The missed burst is a retrospective example of a sampling limitation. It does not establish a role in takeoff or any other movement.
<!-- end-run-record -->
