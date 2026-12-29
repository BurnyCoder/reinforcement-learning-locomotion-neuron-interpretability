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

Each cell below gives sampled observations / all recorded observations. Trips ending at reset contribute their initial observation. Long trips contribute more to these counts.

| Actor | Discovery | Validation | Test |
| --- | ---: | ---: | ---: |
| Ant | 7,470 / 16,616 | 3,717 / 9,922 | 7,466 / 13,149 |
| Car ARS | 8,192 / 62,336 | 4,096 / 31,983 | 8,192 / 61,981 |
| Car PPO | 8,192 / 77,511 | 4,096 / 38,060 | 8,192 / 76,906 |
| PointMass | 8,192 / 256,000 | 4,096 / 128,000 | 8,192 / 256,000 |
| Swimmer | 8,192 / 256,000 | 4,096 / 128,000 | 8,192 / 256,000 |

This retrospective check leaves every original score and exclusion in place. A quiet sample cannot establish inactivity on other inputs. A single departure does not show that the neuron controls movement.
<!-- end-run-record -->
