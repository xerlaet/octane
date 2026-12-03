---
theme: default
title: Rocket League 1v1 Bot
info: |
  CS 6375 solo project — Robert Teal
  A short, controlled PPO reward-shaping study in Rocket League 1v1.
transition: fade
colorSchema: light
class: title-slide
mermaid:
  theme: base
  themeVariables:
    darkMode: false
    background: '#ffffff'
    primaryColor: '#eef6fb'
    primaryTextColor: '#334155'
    primaryBorderColor: '#0072b2'
    lineColor: '#7993a6'
    secondaryColor: '#f1f5f9'
    tertiaryColor: '#f8fafc'
    clusterBkg: '#f1f6fb'
    clusterBorder: '#c7d9e8'
    fontFamily: Arial
fonts:
  sans: Arial
  serif: Georgia
  mono: monospace
  provider: none
drawings:
  persist: false
duration: 2.5min
layout: default
---

# Rocket League 1v1 Bot

### Robert Teal · CS 6375 Machine Learning

<br>

**Can extra rewards help a bot learn better play?**

<!--
About 20 seconds.
I trained a Rocket League one-versus-one bot using PPO. Goals are a sparse
learning signal, especially when a bot barely knows how to drive. My question
was whether rewarding useful intermediate behavior would improve match results
under the same short training budget.
-->

---

# Approach

<div class="text-sm opacity-70">Controlled study · 92 inputs: car, ball, opponent, boost pads</div>

```mermaid {scale: 0.56}
flowchart LR
    I["92 numeric inputs"]
    subgraph Actor["Actor · action selection"]
        direction LR
        A1["256 · ReLU"] --> A2["256 · ReLU"]
        A2 --> A3["90 action probabilities · Softmax"]
    end
    subgraph Critic["Critic · value estimation"]
        direction LR
        C1["256 · ReLU"] --> C2["256 · ReLU"]
        C2 --> C3["1 state-value estimate"]
    end
    I --> A1
    I --> C1
    style Actor fill:#f1f6fb,stroke:#c7d9e8,color:#334155
    style Critic fill:#f1f6fb,stroke:#c7d9e8,color:#334155
```

<div class="text-sm reward-table">

| Reward term | Simple baseline | Shaped |
| --- | ---: | ---: |
| Score / concede | +10 / −10 | +10 / −10 |
| Ball contact | 0.1 | 0.1 |
| Speed toward ball | 0 | 0.001 |
| Ball velocity toward opponent goal | 0 | 0.002 |
| Defensive position | 0 | 0.0002 |

</div>

<div class="text-sm mt-3">3 paired seeds · ~4M transitions/run · validation selection → 600 final matches vs. a scripted chaser</div>

<!--
About 35 seconds.
The actor and critic receive the same ninety-two numeric inputs. Each has two
hidden layers of two hundred fifty-six units. The actor chooses among ninety
controller actions; the critic estimates value during training. The baseline
rewards goals and contact. Shaping adds approach speed, goal-directed ball
velocity, and defensive positioning with the weights shown here. All other
settings are matched: three seeds per method and about four million transitions
per run. Checkpoints are selected before the six hundred final matches.
-->

---

# Key results

<img src="/paired_seeds.png" alt="Paired final results: win rate rises for seeds 101 and 102 but falls for 103; goal difference improves for all three seeds." class="results-figure w-full h-84 object-contain mx-auto" />

<p class="text-center text-xl mt-3"><strong>Shaping helped on average, but didn’t improve every run.</strong></p>

<!--
About 50 seconds.
The left plot shows win rate, and the right shows goal difference. Each line
connects the same training seed across reward conditions. Average win rate rose
from twenty-five to about thirty-four percent, and goal difference improved for
all three seeds. But the green line goes down on win rate. That surprised me:
seed 103 scored more and conceded less on average, yet its wins fell from
twenty-one to eight out of one hundred. Losing by less did not mean winning more.
The result is limited to three training seeds and one scripted opponent, with a
small validation set and no separate test of each shaping term. It does not
establish strength against people in Rocket League.
-->

---

# Final bot & next steps

<video src="./selfplay.mp4" controls playsinline preload="metadata" aria-label="Final bot self-play gameplay" class="h-64 w-full rounded-xl my-4 bg-black" />

**Next step: train a lot more.** Broader opponents, more varied situations,
and improved aerial skills.

<div class="text-sm opacity-60 mt-3">Demo: later development bot, with 103 inputs and 512–512–256 networks.</div>

<!--
About 25 seconds including a roughly 10-second video. Total target: 130 seconds.
After the controlled study, I developed a larger bot with relative observations
and shooting and jumping practice. This self-play clip shows the later bot. The main next step is honestly just training a lot more, against broader
opponents, in more varied situations, and with a focus on improved aerial skills.
-->
