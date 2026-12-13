# Model frontier cross-correlations

Reproduce with `python -m data.elo`. Each cell gives the coefficient and pairwise model count. Cells with fewer than three pairs are omitted. See [methods and sources](elo-methods.md).

## Pearson

| Scale | elo | webdev | agent | vision | document | search | aa_legacy | aa_v5 | gpqa | terminal | mmlu_pro | livebench |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| elo | 1.00 (211) | 0.57 (117) | 0.41 (50) | 0.96 (142) | 0.79 (48) | 0.85 (17) | 0.79 (27) | 0.63 (24) | 0.75 (19) | 0.74 (17) | 0.82 (13) | 0.89 (10) |
| webdev | 0.57 (117) | 1.00 (127) | 0.90 (50) | 0.43 (64) | 0.58 (39) | 0.30 (13) | 0.87 (20) | 0.92 (27) | 0.88 (14) | 0.88 (14) | 0.56 (5) | 0.63 (9) |
| agent | 0.41 (50) | 0.90 (50) | 1.00 (56) | 0.43 (33) | 0.64 (15) | 0.01 (9) | 0.72 (11) | 0.93 (24) | 0.85 (9) | 0.90 (11) | — | 0.59 (9) |
| vision | 0.96 (142) | 0.43 (64) | 0.43 (33) | 1.00 (142) | 0.82 (45) | 0.83 (13) | 0.65 (9) | 0.38 (13) | 0.85 (6) | -0.03 (7) | 1.00 (3) | 0.27 (4) |
| document | 0.79 (48) | 0.58 (39) | 0.64 (15) | 0.82 (45) | 1.00 (48) | 0.49 (7) | — | -0.15 (3) | — | — | — | — |
| search | 0.85 (17) | 0.30 (13) | 0.01 (9) | 0.83 (13) | 0.49 (7) | 1.00 (17) | — | — | — | — | — | — |
| aa_legacy | 0.79 (27) | 0.87 (20) | 0.72 (11) | 0.65 (9) | — | — | 1.00 (66) | 0.78 (14) | 0.90 (29) | 0.94 (15) | 0.83 (21) | 0.80 (10) |
| aa_v5 | 0.63 (24) | 0.92 (27) | 0.93 (24) | 0.38 (13) | -0.15 (3) | — | 0.78 (14) | 1.00 (42) | 0.65 (15) | 0.88 (13) | 0.47 (7) | 0.78 (6) |
| gpqa | 0.75 (19) | 0.88 (14) | 0.85 (9) | 0.85 (6) | — | — | 0.90 (29) | 0.65 (15) | 1.00 (47) | 0.89 (24) | 0.92 (21) | 0.96 (8) |
| terminal | 0.74 (17) | 0.88 (14) | 0.90 (11) | -0.03 (7) | — | — | 0.94 (15) | 0.88 (13) | 0.89 (24) | 1.00 (31) | 0.81 (8) | 0.94 (9) |
| mmlu_pro | 0.82 (13) | 0.56 (5) | — | 1.00 (3) | — | — | 0.83 (21) | 0.47 (7) | 0.92 (21) | 0.81 (8) | 1.00 (28) | — |
| livebench | 0.89 (10) | 0.63 (9) | 0.59 (9) | 0.27 (4) | — | — | 0.80 (10) | 0.78 (6) | 0.96 (8) | 0.94 (9) | — | 1.00 (11) |

## Spearman

| Scale | elo | webdev | agent | vision | document | search | aa_legacy | aa_v5 | gpqa | terminal | mmlu_pro | livebench |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| elo | 1.00 (211) | 0.58 (117) | 0.37 (50) | 0.97 (142) | 0.75 (48) | 0.79 (17) | 0.79 (27) | 0.57 (24) | 0.84 (19) | 0.73 (17) | 0.87 (13) | 0.72 (10) |
| webdev | 0.58 (117) | 1.00 (127) | 0.90 (50) | 0.42 (64) | 0.62 (39) | 0.20 (13) | 0.87 (20) | 0.96 (27) | 0.93 (14) | 0.92 (14) | 0.30 (5) | 0.63 (9) |
| agent | 0.37 (50) | 0.90 (50) | 1.00 (56) | 0.42 (33) | 0.72 (15) | -0.03 (9) | 0.77 (11) | 0.91 (24) | 0.82 (9) | 0.93 (11) | — | 0.70 (9) |
| vision | 0.97 (142) | 0.42 (64) | 0.42 (33) | 1.00 (142) | 0.80 (45) | 0.60 (13) | 0.67 (9) | 0.22 (13) | 0.60 (6) | 0.04 (7) | 1.00 (3) | 0.00 (4) |
| document | 0.75 (48) | 0.62 (39) | 0.72 (15) | 0.80 (45) | 1.00 (48) | 0.54 (7) | — | -0.50 (3) | — | — | — | — |
| search | 0.79 (17) | 0.20 (13) | -0.03 (9) | 0.60 (13) | 0.54 (7) | 1.00 (17) | — | — | — | — | — | — |
| aa_legacy | 0.79 (27) | 0.87 (20) | 0.77 (11) | 0.67 (9) | — | — | 1.00 (66) | 0.81 (14) | 0.97 (29) | 0.94 (15) | 0.96 (21) | 0.59 (10) |
| aa_v5 | 0.57 (24) | 0.96 (27) | 0.91 (24) | 0.22 (13) | -0.50 (3) | — | 0.81 (14) | 1.00 (42) | 0.85 (15) | 0.90 (13) | 0.37 (7) | 0.23 (6) |
| gpqa | 0.84 (19) | 0.93 (14) | 0.82 (9) | 0.60 (6) | — | — | 0.97 (29) | 0.85 (15) | 1.00 (47) | 0.97 (24) | 0.93 (21) | 0.69 (8) |
| terminal | 0.73 (17) | 0.92 (14) | 0.93 (11) | 0.04 (7) | — | — | 0.94 (15) | 0.90 (13) | 0.97 (24) | 1.00 (31) | 0.93 (8) | 0.83 (9) |
| mmlu_pro | 0.87 (13) | 0.30 (5) | — | 1.00 (3) | — | — | 0.96 (21) | 0.37 (7) | 0.93 (21) | 0.93 (8) | 1.00 (28) | — |
| livebench | 0.72 (10) | 0.63 (9) | 0.70 (9) | 0.00 (4) | — | — | 0.59 (10) | 0.23 (6) | 0.69 (8) | 0.83 (9) | — | 1.00 (11) |

## Publisher holdouts

| Scale | Pairs | Pearson | Spearman | Mean absolute error | Median baseline error |
|---|---:|---:|---:|---:|---:|
| Arena WebDev | 117 | 0.57 | 0.58 | 29.0 | 32.8 |
| Arena Agent | 50 | 0.41 | 0.37 | 35.2 | 38.1 |
| Arena Vision | 142 | 0.96 | 0.97 | 15.5 | 57.8 |
| Arena Document | 48 | 0.79 | 0.75 | 20.5 | 27.1 |
| Arena Search | 17 | 0.85 | 0.79 | 21.9 | 32.5 |
| Planner AA (includes proxies) | 27 | 0.79 | 0.79 | 39.5 | 61.3 |
| AA v5 | 24 | 0.63 | 0.57 | 37.3 | 44.2 |
| GPQA Diamond | 19 | 0.75 | 0.84 | 29.5 | 42.9 |
| Terminal-Bench 2.1 | 17 | 0.74 | 0.73 | 31.9 | 42.6 |
| MMLU-Pro | 13 | 0.82 | 0.87 | 34.1 | 54.4 |
| LiveBench task mean | 10 | 0.89 | 0.72 | 28.7 | 30.1 |

## Catalog predictions

| Model | Estimated Elo | Inputs |
|---|---:|---|
| amazon-ergo | 1457 | Arena WebDev 1615.5, Arena Agent -0.04068, AA v5 38 |
| apertus15-70b | 1287 | MMLU-Pro 56.38 (clipped) |
| apertus15-8b | 1287 | MMLU-Pro 48.75 (clipped) |
| command-a-plus-05-2026 | 1397 | Planner AA (includes proxies) 37, AA v5 6 |
| command-r7b-12-2024 | 1277 | Planner AA (includes proxies) 12 |
| cr13 | 1277 | Planner AA (includes proxies) 12 |
| cs22 | 1291 | Planner AA (includes proxies) 15 |
| deepseek-v4.1-flash | 1450 | Arena WebDev 1657.4, Arena Agent -0.00442, Planner AA (includes proxies) 47, AA v5 32 |
| dory1-4b-2loop | 1356 | GPQA Diamond 72.41, Terminal-Bench 2.1 18.1 |
| dv123 | 1359 | Arena WebDev 1195.4, Planner AA (includes proxies) 22 |
| dv24 | 1310 | Planner AA (includes proxies) 19 |
| g12 | 1354 | Planner AA (includes proxies) 25, GPQA Diamond 78.8, MMLU-Pro 77.2 |
| ge2 | 1278 | Planner AA (includes proxies) 12, GPQA Diamond 43.4 (clipped), MMLU-Pro 60 (clipped) |
| ge4 | 1310 | Planner AA (includes proxies) 15, AA v5 5, GPQA Diamond 58.6, MMLU-Pro 69.4 |
| hy4 | 1461 | Arena WebDev 1654.8, Arena Agent 0.05555, AA v5 35 |
| hy4-flash | 1432 | AA v5 24 |
| hy4-preview | 1463 | Arena WebDev 1631.6, Planner AA (includes proxies) 52 |
| kimi-linear-48b | 1394 | Planner AA (includes proxies) 37 |
| kolibri-1-78b-a3.46b | 1374 | GPQA Diamond 84.3, Terminal-Bench 2.1 27.7, MMLU-Pro 80 |
| laguna-m1 | 1423 | Arena WebDev 1350, Planner AA (includes proxies) 44 |
| laguna-s-2-1 | 1431 | Planner AA (includes proxies) 45 |
| laguna-xs-2-1 | 1394 | Planner AA (includes proxies) 37 |
| lfm2.5-1.2b-instruct | 1278 | Planner AA (includes proxies) 8, GPQA Diamond 38.89 (clipped), MMLU-Pro 44.35 (clipped) |
| lfm2.5-1.2b-thinking | 1278 | Planner AA (includes proxies) 8, GPQA Diamond 37.86 (clipped), MMLU-Pro 49.65 (clipped) |
| lfm2.5-2.6b | 1293 | Planner AA (includes proxies) 10, GPQA Diamond 57.78 |
| lfm2.5-24b-a2b | 1378 | GPQA Diamond 74.42 |
| lfm2.5-350m | 1278 | Planner AA (includes proxies) 7 (clipped), GPQA Diamond 30.64 (clipped), MMLU-Pro 20.01 (clipped) |
| lfm2.5-8b-a1b | 1286 | Planner AA (includes proxies) 14 |
| lfm2.5-vl-3b | 1267 | Planner AA (includes proxies) 10 |
| lfm3-1.7b | 1339 | AA v5 6, GPQA Diamond 63.37, Terminal-Bench 2.1 12.92 (clipped) |
| lfm3-vl-2b | 1397 | AA v5 2 (clipped) |
| ling32-air | 1430 | AA v5 23 |
| ling32-flash | 1448 | AA v5 33 |
| mellum2.1-12b-a2.5b-thinking | 1341 | GPQA Diamond 64.6, Terminal-Bench 2.1 17.4 |
| mi7 | 1258 | Planner AA (includes proxies) 7 (clipped) |
| mimo-v2.6-distill-qwen-9b | 1373 | Terminal-Bench 2.1 37.1 |
| mimo-v2.6-flash-rl | 1459 | Terminal-Bench 2.1 87.6 |
| mimo-v2.6-pro-rl | 1460 | Terminal-Bench 2.1 89.9 (clipped) |
| minicpm5-15b-a2.5b | 1404 | AA v5 11, MMLU-Pro 83.5 |
| minimax-m3.1-flash | 1446 | Arena WebDev 1583, Arena Agent -0.05743, AA v5 29 |
| ms4 | 1353 | Planner AA (includes proxies) 19, AA v5 4 |
| muse-spark-open-816b-a42b | 1440 | Arena WebDev 1523.5, AA v5 25 |
| n14 | 1331 | Planner AA (includes proxies) 16, GPQA Diamond 71.2 |
| n3 | 1288 | Planner AA (includes proxies) 11, GPQA Diamond 53.4 |
| n8 | 1321 | Planner AA (includes proxies) 15, GPQA Diamond 66.8 |
| nanbeige43-33b | 1431 | AA v5 20, GPQA Diamond 89.5, Terminal-Bench 2.1 80.9 |
| nem3no | 1342 | Planner AA (includes proxies) 26 |
| nemotron35-bolt-74b | 1408 | GPQA Diamond 86.43, Terminal-Bench 2.1 50.98 |
| north-mini-code-1-0 | 1395 | Planner AA (includes proxies) 37, AA v5 3 (clipped) |
| q08 | 1279 | Planner AA (includes proxies) 11, MMLU-Pro 29.7 (clipped) |
| q2 | 1296 | Planner AA (includes proxies) 16, GPQA Diamond 58.48, MMLU-Pro 55.3 (clipped) |
| q4 | 1367 | Planner AA (includes proxies) 27, GPQA Diamond 76.2, MMLU-Pro 79.1 |
| q9 | 1381 | Planner AA (includes proxies) 32, GPQA Diamond 81.7, Terminal-Bench 2.1 27, MMLU-Pro 82.5 |
| qwen38-2.4t-a95b | 1466 | Planner AA (includes proxies) 59 (clipped), GPQA Diamond 92 |
| qwen38-flash-next | 1456 | Arena WebDev 1625.5, Arena Agent -0.06465, Planner AA (includes proxies) 56, AA v5 28, GPQA Diamond 91.7, Terminal-Bench 2.1 85.8, LiveBench task mean 77.3 |
| qwen4-35b-a3b | 1451 | Arena WebDev 1565.2, Arena Agent -0.01694, AA v5 25 |
| recursive-flint-40b-a2.5b | 1403 | Terminal-Bench 2.1 54.9 |
| ternary-bonsai-2-27b | 1409 | GPQA Diamond 85.8, Terminal-Bench 2.1 52.8 |
| ternary-bonsai-2-2b | 1278 | GPQA Diamond 39.6 (clipped) |
| ternary-bonsai-2-4b | 1341 | GPQA Diamond 63.84 |
| ternary-bonsai-2-9b | 1362 | GPQA Diamond 69.9 |
| ternary-bonsai-2.5-27b | 1418 | GPQA Diamond 87.7, Terminal-Bench 2.1 60.1 |
| tiny-aya-earth | 1258 | Planner AA (includes proxies) 8 |
| tiny-aya-fire | 1258 | Planner AA (includes proxies) 8 |
| tiny-aya-global | 1258 | Planner AA (includes proxies) 8 |
| tiny-aya-water | 1258 | Planner AA (includes proxies) 8 |
| zaya1-8b | 1333 | Planner AA (includes proxies) 24, GPQA Diamond 71, MMLU-Pro 74.2 |
