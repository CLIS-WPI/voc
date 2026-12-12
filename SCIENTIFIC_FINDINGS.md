# Scientific findings

The frozen sensing stack does not make reliable 200 ms detection achievable at its configured 10 dB operating point, even when the scheduler is given the exact onset. A larger confirmatory run of the current Oracle, or of the current 66 ms detector, would measure a small timely-detection rate. It would not answer whether a better score could.

The audit used commit `f51a1e5` in an isolated worktree. Development seeds were 4000–4119 (120 worlds, 105 eligible events). Historical test seeds 5000–5029 and the reserved range 10000–11499 were not read. Artifacts are `feasibility_results.csv`, `feasibility_heatmap.pdf`, and `audit/independent-oracle/`.

## The binding limit is the motion score at 10 dB

Once the token bucket grants every symbol, extra budget does not help. A grant is still not a complete observation: the opportunity mask drops about one symbol in five, and the score ignores the resulting gap. The offline rows below keep every symbol.

- Native 66 ms look, every symbol, started at the onset: **0/105**. The online policy with a full token grant detects **4/105** (Wilson 95% interval 0.015 to 0.094) at a mean latency of 137 ms, which is a second look.
- A genie that slides that 66 ms look after seeing the score detects **5/105**.
- Twelve symbols spread over 148.5 ms, every symbol, started at the onset: **28/105** (Wilson 0.191 to 0.358).
- The same long look, online, with every request granted and the busy mask left on: **50/105** (Wilson 0.383 to 0.571), latency 150 ms. It beats the full-sample onset placement because dropped symbols change the score.
- A genie that places the 148.5 ms look after seeing the scores reaches **59/105** (Wilson 0.466 to 0.653). That is the best single-look placement bound inside 200 ms. The point estimate is 56%. The interval still includes values below 50%, and 80% is unmet. The genie is not an online scheduler.

The same native look at **30 dB** detects **105/105** events, each at **67.5 ms**, the aperture plus the 1.5 ms processing delay. At 20 dB it detects 76/105. At 0 dB and −10 dB it detects none. The scheduler, the deadline, and the one-look latency bound are capable of a timely alarm when the echo dominates the temporal difference. At the configured 10 dB they usually do not.

Annotated onset is the instant speed exceeds 0.10 m/s and stays there. On seed 4001 the speed is 0.10 m/s at onset and 0.29 m/s at 200 ms. With every requested symbol granted, the first 66 ms look on that event scores \(z=0.013\) and does not alarm. The positive training class has mean 0.106 and the idle class has mean 0 and standard deviation 0.047, because windows are labeled “moving” whenever they start inside an event. The likelihood was fit to that mixture. A score must reach about 0.20, or fall to about \(-0.23\), before one update can cross \(A=8\). Most 10 dB looks at onset do neither.

## The current Oracle is a weak scheduler and a poor ceiling

The committed Oracle drops an onset 50 ms after it happens, centers the look on the onset, never applies the detector recovery drift, and still takes idle looks every 180 ms. On the native geometry it detects 2/105 events at a 5% budget and **0/105** when the look is fully granted. Aligning the same full look to the onset changes that to 4/105. Both results say the event is usually invisible to this score. Fixing the Oracle’s horizon will not create a 200 ms detector at 10 dB.

Oracle v2, which keeps searching for 1 s, detects 43/105 at a 5% budget, where only 8 of 12 symbols are granted, and 5/105 when all 12 are granted. The apparent gain is in the thinned-look regime.

## High alarm rates at low budget are a different statistic

`motion_score` ignores the time gap between the samples it subtracts. The bucket denies symbols whenever the refill cannot pay for the requested spacing. The surviving pairs are farther apart, the score variance changes, and the two-sided likelihood treats both a large positive score and a large negative score as alarm evidence (\(z=-0.5\) already has likelihood ratio \(+8\)).

That mechanism produces the bright cells in `feasibility_heatmap.pdf`:

- 36 ms look, 2.5% budget, 3 of 7 symbols granted: 88/105 event-window alarms.
- The same look fully granted: 34/105.
- 12 ms look, budget at least 10%: 84/105 event-window alarms, while continuous sensing with that look produces **55 false alarms per idle minute**.

The onset-gated policy reports **zero** idle false alarms, and with about 75 idle minutes the Poisson upper bound is 0.040 per minute. It reports that because it takes no idle samples. Continuous sensing is the measurement that asks whether the detector meets 1 per minute. Under that measurement, the cells with high event-window rates fail. Among the cells whose one-sided 95% false-alarm upper bound is at most 1 per minute, the best continuous result is the 48 ms aperture: 16/105 timely, 0.79 false alarms per minute, upper bound 0.98. The native 66 ms look is stricter on false alarms (7/105 timely, 0.027 per minute, upper bound 0.084). Neither is near 50% detection. An earlier sentence that put the best false-alarm-feasible continuous result at 7/105 was wrong; that figure is only the 66 ms row.

## Targets

At 10 dB and a 200 ms deadline, the targets 80%, 90%, 95%, and 99% are unmet for every reference in the audit, including the score-aware genie. A confirmed 50% is also unmet: the best full-sample onset placement is 28/105, the best online long look is 50/105 with busy symbols still missing, and the genie’s 59/105 has a Wilson lower bound of 0.466.

A 99% claim is out of reach of this sample size even in the best case: 105/105 has a Wilson lower bound of 0.965. The 30 dB run is 105/105 and still does not establish 99%.

Enforcing the 250 ms cooldown yields 0/105 timely detections on a full 66 ms look, because a second look cannot start before the deadline and the first look does not cross \(A=8\). Removing busy opportunities or the 1.5 ms processing delay does not repair the 10 dB full-look result (1/105 and 3/105).

## Before a larger experiment

Three facts are solid enough to act on without another 1,500-world run of this detector.

1. Give the score a one-sided motion alternative, or replace the temporal difference with a statistic that uses the known sample times. The present likelihood alarms on quiet outliers.
2. Treat a fully granted look as the detector under test. Partial admission changes the score and inflates event-window alarms.
3. Calibrate the false-alarm rate with sensing left on during idle time. An onset-gated policy that never looks while idle will satisfy a 1/min rule for any threshold.

The 20–30 dB runs show that the rest of the stack can finish one look inside the deadline when the echo is strong. The open scientific question is whether a different score can do that at 10 dB. The current Oracle and the current 66 ms likelihood are the wrong instruments for that question.
