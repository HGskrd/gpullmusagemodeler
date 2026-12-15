# Model frontier cross-correlations

Reproduce with `python -m data.elo`. Each cell gives the coefficient and pairwise model count. Cells with fewer than three pairs are omitted. See [methods and sources](elo-methods.md).

## Pearson

| Scale | elo | open_llm | eq3 | writing | lcr | webdev | agent | vision | document | search | aa_legacy | aa_v5 | gpqa | terminal | mmlu_pro | livebench | swe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| elo | 1.00 (271) | 0.76 (41) | 0.92 (57) | 0.89 (77) | 0.90 (33) | 0.57 (117) | 0.41 (50) | 0.96 (142) | 0.79 (48) | 0.85 (17) | 0.79 (27) | 0.63 (24) | 0.88 (37) | 0.83 (32) | 0.95 (38) | 0.89 (10) | 0.55 (22) |
| open_llm | 0.76 (41) | 1.00 (44) | 0.28 (5) | 0.20 (7) | — | — | — | — | — | — | 0.86 (6) | — | — | — | 0.56 (16) | — | — |
| eq3 | 0.92 (57) | 0.28 (5) | 1.00 (60) | 0.92 (51) | 0.74 (10) | 0.63 (19) | — | 0.85 (30) | 0.53 (14) | — | 0.47 (8) | -0.16 (4) | 0.67 (13) | 0.75 (11) | 0.82 (12) | — | 0.38 (8) |
| writing | 0.89 (77) | 0.20 (7) | 0.92 (51) | 1.00 (81) | 0.91 (15) | 0.77 (35) | 0.73 (11) | 0.83 (37) | 0.68 (16) | 0.23 (3) | 0.86 (18) | 0.83 (10) | 0.71 (20) | 0.90 (19) | 0.74 (16) | 0.71 (6) | 0.66 (12) |
| lcr | 0.90 (33) | — | 0.74 (10) | 0.91 (15) | 1.00 (59) | 0.68 (20) | 0.76 (13) | 0.86 (12) | -0.34 (3) | — | 0.87 (35) | 0.71 (24) | 0.87 (54) | 0.86 (44) | 0.89 (19) | 0.97 (5) | 0.86 (17) |
| webdev | 0.57 (117) | — | 0.63 (19) | 0.77 (35) | 0.68 (20) | 1.00 (127) | 0.90 (50) | 0.43 (64) | 0.58 (39) | 0.30 (13) | 0.87 (20) | 0.92 (27) | 0.86 (19) | 0.90 (20) | 0.56 (5) | 0.63 (9) | 0.35 (16) |
| agent | 0.41 (50) | — | — | 0.73 (11) | 0.76 (13) | 0.90 (50) | 1.00 (56) | 0.43 (33) | 0.64 (15) | 0.01 (9) | 0.72 (11) | 0.93 (24) | 0.57 (10) | 0.86 (13) | — | 0.59 (9) | 0.33 (9) |
| vision | 0.96 (142) | — | 0.85 (30) | 0.83 (37) | 0.86 (12) | 0.43 (64) | 0.43 (33) | 1.00 (142) | 0.82 (45) | 0.83 (13) | 0.65 (9) | 0.38 (13) | 0.87 (11) | 0.66 (13) | 0.86 (10) | 0.27 (4) | -0.35 (8) |
| document | 0.79 (48) | — | 0.53 (14) | 0.68 (16) | -0.34 (3) | 0.58 (39) | 0.64 (15) | 0.82 (45) | 1.00 (48) | 0.49 (7) | — | -0.15 (3) | — | -0.35 (4) | — | — | — |
| search | 0.85 (17) | — | — | 0.23 (3) | — | 0.30 (13) | 0.01 (9) | 0.83 (13) | 0.49 (7) | 1.00 (17) | — | — | — | — | — | — | — |
| aa_legacy | 0.79 (27) | 0.86 (6) | 0.47 (8) | 0.86 (18) | 0.87 (35) | 0.87 (20) | 0.72 (11) | 0.65 (9) | — | — | 1.00 (66) | 0.78 (14) | 0.81 (42) | 0.96 (36) | 0.84 (26) | 0.80 (10) | 0.77 (25) |
| aa_v5 | 0.63 (24) | — | -0.16 (4) | 0.83 (10) | 0.71 (24) | 0.92 (27) | 0.93 (24) | 0.38 (13) | -0.15 (3) | — | 0.78 (14) | 1.00 (42) | 0.69 (21) | 0.87 (22) | 0.47 (7) | 0.78 (6) | 0.65 (13) |
| gpqa | 0.88 (37) | — | 0.67 (13) | 0.71 (20) | 0.87 (54) | 0.86 (19) | 0.57 (10) | 0.87 (11) | — | — | 0.81 (42) | 0.69 (21) | 1.00 (74) | 0.79 (54) | 0.92 (27) | 0.96 (8) | 0.82 (29) |
| terminal | 0.83 (32) | — | 0.75 (11) | 0.90 (19) | 0.86 (44) | 0.90 (20) | 0.86 (13) | 0.66 (13) | -0.35 (4) | — | 0.96 (36) | 0.87 (22) | 0.79 (54) | 1.00 (63) | 0.70 (20) | 0.94 (9) | 0.84 (29) |
| mmlu_pro | 0.95 (38) | 0.56 (16) | 0.82 (12) | 0.74 (16) | 0.89 (19) | 0.56 (5) | — | 0.86 (10) | — | — | 0.84 (26) | 0.47 (7) | 0.92 (27) | 0.70 (20) | 1.00 (53) | 0.99 (3) | 0.55 (15) |
| livebench | 0.89 (10) | — | — | 0.71 (6) | 0.97 (5) | 0.63 (9) | 0.59 (9) | 0.27 (4) | — | — | 0.80 (10) | 0.78 (6) | 0.96 (8) | 0.94 (9) | 0.99 (3) | 1.00 (11) | 0.97 (6) |
| swe | 0.55 (22) | — | 0.38 (8) | 0.66 (12) | 0.86 (17) | 0.35 (16) | 0.33 (9) | -0.35 (8) | — | — | 0.77 (25) | 0.65 (13) | 0.82 (29) | 0.84 (29) | 0.55 (15) | 0.97 (6) | 1.00 (38) |

## Spearman

| Scale | elo | open_llm | eq3 | writing | lcr | webdev | agent | vision | document | search | aa_legacy | aa_v5 | gpqa | terminal | mmlu_pro | livebench | swe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| elo | 1.00 (271) | 0.79 (41) | 0.93 (57) | 0.86 (77) | 0.88 (33) | 0.58 (117) | 0.37 (50) | 0.97 (142) | 0.75 (48) | 0.79 (17) | 0.79 (27) | 0.57 (24) | 0.89 (37) | 0.81 (32) | 0.96 (38) | 0.72 (10) | 0.45 (22) |
| open_llm | 0.79 (41) | 1.00 (44) | -0.10 (5) | 0.18 (7) | — | — | — | — | — | — | 0.55 (6) | — | — | — | 0.62 (16) | — | — |
| eq3 | 0.93 (57) | -0.10 (5) | 1.00 (60) | 0.92 (51) | 0.83 (10) | 0.79 (19) | — | 0.91 (30) | 0.62 (14) | — | 0.67 (8) | -0.26 (4) | 0.77 (13) | 0.83 (11) | 0.78 (12) | — | 0.33 (8) |
| writing | 0.86 (77) | 0.18 (7) | 0.92 (51) | 1.00 (81) | 0.97 (15) | 0.71 (35) | 0.78 (11) | 0.83 (37) | 0.72 (16) | 0.50 (3) | 0.82 (18) | 0.79 (10) | 0.88 (20) | 0.91 (19) | 0.79 (16) | 0.94 (6) | 0.75 (12) |
| lcr | 0.88 (33) | — | 0.83 (10) | 0.97 (15) | 1.00 (59) | 0.70 (20) | 0.82 (13) | 0.65 (12) | -0.50 (3) | — | 0.90 (35) | 0.83 (24) | 0.92 (54) | 0.92 (44) | 0.96 (19) | 0.30 (5) | 0.77 (17) |
| webdev | 0.58 (117) | — | 0.79 (19) | 0.71 (35) | 0.70 (20) | 1.00 (127) | 0.90 (50) | 0.42 (64) | 0.62 (39) | 0.20 (13) | 0.87 (20) | 0.96 (27) | 0.92 (19) | 0.92 (20) | 0.30 (5) | 0.63 (9) | 0.63 (16) |
| agent | 0.37 (50) | — | — | 0.78 (11) | 0.82 (13) | 0.90 (50) | 1.00 (56) | 0.42 (33) | 0.72 (15) | -0.03 (9) | 0.77 (11) | 0.91 (24) | 0.82 (10) | 0.87 (13) | — | 0.70 (9) | 0.26 (9) |
| vision | 0.97 (142) | — | 0.91 (30) | 0.83 (37) | 0.65 (12) | 0.42 (64) | 0.42 (33) | 1.00 (142) | 0.80 (45) | 0.60 (13) | 0.67 (9) | 0.22 (13) | 0.70 (11) | 0.35 (13) | 0.58 (10) | 0.00 (4) | -0.24 (8) |
| document | 0.75 (48) | — | 0.62 (14) | 0.72 (16) | -0.50 (3) | 0.62 (39) | 0.72 (15) | 0.80 (45) | 1.00 (48) | 0.54 (7) | — | -0.50 (3) | — | -0.40 (4) | — | — | — |
| search | 0.79 (17) | — | — | 0.50 (3) | — | 0.20 (13) | -0.03 (9) | 0.60 (13) | 0.54 (7) | 1.00 (17) | — | — | — | — | — | — | — |
| aa_legacy | 0.79 (27) | 0.55 (6) | 0.67 (8) | 0.82 (18) | 0.90 (35) | 0.87 (20) | 0.77 (11) | 0.67 (9) | — | — | 1.00 (66) | 0.81 (14) | 0.87 (42) | 0.95 (36) | 0.96 (26) | 0.59 (10) | 0.82 (25) |
| aa_v5 | 0.57 (24) | — | -0.26 (4) | 0.79 (10) | 0.83 (24) | 0.96 (27) | 0.91 (24) | 0.22 (13) | -0.50 (3) | — | 0.81 (14) | 1.00 (42) | 0.80 (21) | 0.84 (22) | 0.37 (7) | 0.23 (6) | 0.73 (13) |
| gpqa | 0.89 (37) | — | 0.77 (13) | 0.88 (20) | 0.92 (54) | 0.92 (19) | 0.82 (10) | 0.70 (11) | — | — | 0.87 (42) | 0.80 (21) | 1.00 (74) | 0.93 (54) | 0.95 (27) | 0.69 (8) | 0.80 (29) |
| terminal | 0.81 (32) | — | 0.83 (11) | 0.91 (19) | 0.92 (44) | 0.92 (20) | 0.87 (13) | 0.35 (13) | -0.40 (4) | — | 0.95 (36) | 0.84 (22) | 0.93 (54) | 1.00 (63) | 0.92 (20) | 0.83 (9) | 0.86 (29) |
| mmlu_pro | 0.96 (38) | 0.62 (16) | 0.78 (12) | 0.79 (16) | 0.96 (19) | 0.30 (5) | — | 0.58 (10) | — | — | 0.96 (26) | 0.37 (7) | 0.95 (27) | 0.92 (20) | 1.00 (53) | 1.00 (3) | 0.53 (15) |
| livebench | 0.72 (10) | — | — | 0.94 (6) | 0.30 (5) | 0.63 (9) | 0.70 (9) | 0.00 (4) | — | — | 0.59 (10) | 0.23 (6) | 0.69 (8) | 0.83 (9) | 1.00 (3) | 1.00 (11) | 0.37 (6) |
| swe | 0.45 (22) | — | 0.33 (8) | 0.75 (12) | 0.77 (17) | 0.63 (16) | 0.26 (9) | -0.24 (8) | — | — | 0.82 (25) | 0.73 (13) | 0.80 (29) | 0.86 (29) | 0.53 (15) | 0.37 (6) | 1.00 (38) |

## Publisher holdouts

| Original coverage | Models | Original median MAE | Prior adjusted MAE | Expanded MAE | Improved vs prior |
|---|---:|---:|---:|---:|---:|
| All | 36 | 37.1 | 20.3 | 18.6 | 21 |
| One | 6 | 82.9 | 29.0 | 19.6 | 4 |
| Multiple | 30 | 27.9 | 18.6 | 18.3 | 17 |

| Added scale | Rated pairs | Unrated models |
|---|---:|---:|
| Open LLM Leaderboard v2 | 41 | 3 |
| EQ-Bench 3 | 57 | 3 |
| Creative Writing v3 | 77 | 4 |
| AA Long Context Reasoning (%) | 33 | 26 |

| Supplemental measurements | Rated | Unrated | Unrated used in estimates |
|---|---:|---:|---:|
| GPQA Diamond | 18 | 9 | 9 |
| MMLU-Pro | 25 | 0 | 0 |
| SWE-bench Verified | 22 | 16 | 5 |
| Terminal-Bench 2.1 | 15 | 17 | 17 |

The 60 newly matched external models have publisher-held-out MAE of 33.2 Elo. These use only the benchmark median because catalog size and month data are unavailable.

### Catalog backtest, largest absolute errors first

Arena bounds describe the published ratings. They are separate from prediction errors. Both estimates exclude the entire publisher.

| Model | Publisher | Votes | Arena bounds | Rating | Prior | Expanded | Absolute error |
|---|---|---:|---:|---:|---:|---:|---:|
| inkling-2-mini | thinky | 1793 | 1329.3–1358.1 | 1344 | 1400.0 | 1408.4 | 64.4 |
| mm31 | mistral | 94641 | 1421.9–1427.1 | 1425 | 1370.9 | 1369.2 | 55.8 |
| g26 | google | 6060 | 1426.7–1441.6 | 1434 | 1382.7 | 1382.2 | 51.8 |
| glm53f | zai | 57426 | 1467.5–1476.0 | 1472 | 1422.1 | 1422.9 | 49.1 |
| gpt-oss-20b | openai | 10393 | 1281.2–1294.0 | 1288 | 1328.2 | 1325.4 | 37.4 |
| inkling-2-small | thinky | 2682 | 1391.2–1414.5 | 1403 | 1427.9 | 1434.0 | 31.0 |
| llama33-70b | meta | 54472 | 1270.8–1277.8 | 1274 | 1288.1 | 1303.2 | 29.2 |
| g31 | google | 6118 | 1435.5–1450.3 | 1443 | 1423.2 | 1415.3 | 27.7 |
| muse-glimmer-30b | meta | 3784 | 1379.3–1398.8 | 1389 | 1416.4 | 1416.3 | 27.3 |
| glm53 | zai | 35486 | 1470.1–1479.1 | 1475 | 1446.1 | 1448.4 | 26.6 |
| nemotron35-lightning | nvidia | 25011 | 1324.3–1334.9 | 1330 | 1360.8 | 1356.6 | 26.6 |
| mistral-large-4 | mistral | 10705 | 1406.5–1420.8 | 1414 | 1439.8 | 1440.2 | 26.2 |
| nem3s | nvidia | 7835 | 1370.2–1384.3 | 1377 | 1405.2 | 1398.3 | 21.3 |
| mistral-medium-3.5 | mistral | 11621 | 1414.3–1427.1 | 1421 | 1448.5 | 1440.8 | 19.8 |
| glm45a | zai | 30590 | 1379.4–1387.9 | 1384 | 1328.2 | 1365.3 | 18.7 |
| ml3 | mistral | 88330 | 1425.9–1431.5 | 1429 | 1413.7 | 1410.4 | 18.6 |
| granite42-8b | ibm | 3174 | 1307.3–1329.7 | 1319 | 1344.0 | 1337.5 | 18.5 |
| deepseek-v4-pro | deepseek | 9529 | 1437.9–1451.2 | 1445 | 1463.8 | 1463.2 | 18.2 |
| granite42-30b | ibm | 3304 | 1350.3–1371.5 | 1361 | 1382.7 | 1375.1 | 14.1 |
| inkling | thinky | 55011 | 1440.1–1447.9 | 1444 | 1429.3 | 1430.0 | 14.0 |
| nemotron35-super-vl | nvidia | 4036 | 1397.9–1417.0 | 1407 | 1397.9 | 1398.3 | 8.7 |
| minimax3 | minimax | 77768 | 1422.7–1429.8 | 1426 | 1434.1 | 1434.5 | 8.5 |
| l8 | meta | 49605 | 1182.5–1190.7 | 1187 | 1212.0 | 1195.4 | 8.4 |
| beam-1.0-501b-a23b | reflection | 3989 | 1414.0–1433.3 | 1424 | 1415.0 | 1416.1 | 7.9 |
| granite42-3b | ibm | 3169 | 1281.0–1304.3 | 1293 | 1306.8 | 1299.7 | 6.7 |
| q35 | alibaba | 30092 | 1390.5–1399.0 | 1395 | 1395.8 | 1388.4 | 6.6 |
| gpt-oss-120b | openai | 30104 | 1361.1–1369.8 | 1365 | 1363.4 | 1359.3 | 5.7 |
| ms32 | mistral | 17427 | 1333.1–1343.5 | 1338 | 1337.9 | 1333.9 | 4.1 |
| glm47f | zai | 11916 | 1345.0–1356.4 | 1351 | 1345.7 | 1354.9 | 3.9 |
| qwen38-27b | alibaba | 37444 | 1433.3–1442.1 | 1438 | 1433.2 | 1434.1 | 3.9 |
| kimi-k3 | moonshot | 45111 | 1470.6–1478.9 | 1475 | 1474.2 | 1476.8 | 1.8 |
| inkling-small-preview | thinky | 37427 | 1409.4–1418.5 | 1414 | 1415.0 | 1415.7 | 1.7 |
| mx87 | mistral | 73503 | 1127.3–1135.8 | 1132 | 1151.9 | 1133.5 | 1.5 |
| deepseek-v4-flash | deepseek | 51186 | 1427.8–1435.8 | 1432 | 1432.9 | 1431.3 | 0.7 |
| kimi-k3.1-pro | moonshot | 7378 | 1451.1–1466.7 | 1459 | 1459.5 | 1459.7 | 0.7 |
| glm47 | zai | 12151 | 1429.4–1441.4 | 1435 | 1434.1 | 1434.4 | 0.6 |

### Single benchmarks before adjustment

| Scale | Pairs | Pearson | Spearman | Mean absolute error | Median baseline error |
|---|---:|---:|---:|---:|---:|
| Open LLM Leaderboard v2 | 41 | 0.76 | 0.79 | 38.0 | 70.5 |
| EQ-Bench 3 | 57 | 0.92 | 0.93 | 29.0 | 72.1 |
| Creative Writing v3 | 77 | 0.89 | 0.86 | 38.5 | 79.6 |
| AA Long Context Reasoning (%) | 33 | 0.90 | 0.88 | 28.8 | 77.6 |
| Arena WebDev | 117 | 0.57 | 0.58 | 29.0 | 32.8 |
| Arena Agent | 50 | 0.41 | 0.37 | 35.2 | 38.1 |
| Arena Vision | 142 | 0.96 | 0.97 | 15.5 | 57.8 |
| Arena Document | 48 | 0.79 | 0.75 | 20.5 | 27.1 |
| Arena Search | 17 | 0.85 | 0.79 | 21.9 | 32.5 |
| Planner AA (includes proxies) | 27 | 0.79 | 0.79 | 39.5 | 61.3 |
| AA v5 | 24 | 0.63 | 0.57 | 37.3 | 44.2 |
| GPQA Diamond | 37 | 0.88 | 0.89 | 28.4 | 70.9 |
| Terminal-Bench 2.1 | 32 | 0.83 | 0.81 | 31.0 | 58.0 |
| MMLU-Pro | 38 | 0.95 | 0.96 | 29.8 | 86.6 |
| LiveBench task mean | 10 | 0.89 | 0.72 | 28.7 | 30.1 |
| SWE-bench Verified | 22 | 0.55 | 0.45 | 34.0 | 44.3 |

## Catalog predictions

| Model | Estimated Elo | Inputs |
|---|---:|---|
| amazon-ergo | 1444 | Arena WebDev 1615.5, Arena Agent -0.04068, AA v5 38, Creative Writing v3 2066.5, 55.00B active, Vintage 2026-11 |
| apertus15-70b | 1289 | MMLU-Pro 56.38, 71.71B active, Vintage 2026-07 |
| apertus15-8b | 1226 | MMLU-Pro 48.75, 8.61B active, Vintage 2026-07 |
| command-a-plus-05-2026 | 1391 | Planner AA (includes proxies) 37, AA v5 6, AA Long Context Reasoning (%) 52.667, GPQA Diamond (AA) 76.061, Terminal-Bench 2.1 (AA) 22.846, 25.00B active, Vintage 2026-05 |
| command-r7b-12-2024 | 1225 | Planner AA (includes proxies) 12, Open LLM Leaderboard v2 31.618, 7.00B active, Vintage 2024-12 |
| cr13 | 1196 | Planner AA (includes proxies) 12, 1.30B active, Vintage 2024-01, Active size outside training range |
| cs22 | 1203 | Planner AA (includes proxies) 15, Open LLM Leaderboard v2 23.28, 22.00B active, Vintage 2024-05 |
| deepseek-v4.1-flash | 1420 | Arena WebDev 1657.4, Arena Agent -0.00442, Planner AA (includes proxies) 47, AA v5 32, AA Long Context Reasoning (%) 82.667, 16.00B active, Vintage 2026-10 |
| dory1-4b-2loop | 1324 | GPQA Diamond 72.41, Terminal-Bench 2.1 18.1, 3.98B active, Vintage 2026-10 |
| dv123 | 1437 | Arena WebDev 1195.4, Planner AA (includes proxies) 22, SWE-bench Verified (card) 72.2, 123.00B active, Vintage 2025-11 |
| dv24 | 1379 | Planner AA (includes proxies) 19, SWE-bench Verified (card) 68, 24.00B active, Vintage 2025-11 |
| g12 | 1365 | Planner AA (includes proxies) 25, GPQA Diamond 78.8, MMLU-Pro 77.2, EQ-Bench 3 1415.6, Creative Writing v3 1289.5, AA Long Context Reasoning (%) 63.667, Terminal-Bench 2.1 (AA) 27.341, 11.95B active, Vintage 2026-05 |
| ge2 | 1285 | Planner AA (includes proxies) 12, GPQA Diamond 43.4, MMLU-Pro 60, AA Long Context Reasoning (%) 16.333, Terminal-Bench 2.1 (AA) 0.375 (clipped), 2.30B active, Vintage 2026-03, Active size outside training range |
| ge4 | 1325 | Planner AA (includes proxies) 15, AA v5 5, GPQA Diamond 58.6, MMLU-Pro 69.4, EQ-Bench 3 1272.6, Creative Writing v3 1092.7, AA Long Context Reasoning (%) 32, Terminal-Bench 2.1 (AA) 1.873 (clipped), 4.70B active, Vintage 2026-03 |
| hy4 | 1448 | Arena WebDev 1654.8, Arena Agent 0.05555, AA v5 35, 49.00B active, Vintage 2026-10 |
| hy4-flash | 1400 | AA v5 24, 11.30B active, Vintage 2026-11 |
| hy4-preview | 1457 | Arena WebDev 1631.6, Planner AA (includes proxies) 52, 49.00B active, Vintage 2026-08 |
| kimi-linear-48b | 1310 | Planner AA (includes proxies) 37, AA Long Context Reasoning (%) 28, GPQA Diamond (AA) 41.212 (clipped), 3.00B active, Vintage 2025-10 |
| kolibri-1-78b-a3.46b | 1334 | GPQA Diamond 84.3, Terminal-Bench 2.1 27.7, MMLU-Pro 80, 3.46B active, Vintage 2026-10 |
| laguna-m1 | 1419 | Arena WebDev 1350, Planner AA (includes proxies) 44, SWE-bench Verified (card) 74.6, 23.00B active, Vintage 2026-06 |
| laguna-s-2-1 | 1410 | Planner AA (includes proxies) 45, Terminal-Bench 2.1 (card) 70.2, 8.00B active, Vintage 2026-07 |
| laguna-xs-2-1 | 1373 | Planner AA (includes proxies) 37, SWE-bench Verified (card) 70.9, 3.00B active, Vintage 2026-06 |
| lfm2.5-1.2b-instruct | 1249 | Planner AA (includes proxies) 8, GPQA Diamond 38.89 (clipped), MMLU-Pro 44.35, AA Long Context Reasoning (%) 0, 1.17B active, Vintage 2026-01, Active size outside training range |
| lfm2.5-1.2b-thinking | 1249 | Planner AA (includes proxies) 8, GPQA Diamond 37.86 (clipped), MMLU-Pro 49.65, AA Long Context Reasoning (%) 0, 1.17B active, Vintage 2026-01, Active size outside training range |
| lfm2.5-2.6b | 1277 | Planner AA (includes proxies) 10, GPQA Diamond 57.78, AA Long Context Reasoning (%) 5.667, Terminal-Bench 2.1 (AA) 4.494, 2.70B active, Vintage 2026-07, Active size outside training range |
| lfm2.5-24b-a2b | 1328 | GPQA Diamond 74.42, SWE-bench Verified (card) 51, 2.45B active, Vintage 2026-10, Active size outside training range |
| lfm2.5-350m | 1221 | Planner AA (includes proxies) 7 (clipped), GPQA Diamond 30.64 (clipped), MMLU-Pro 20.01 (clipped), 0.35B active, Vintage 2026-03, Active size outside training range |
| lfm2.5-8b-a1b | 1267 | Planner AA (includes proxies) 14, AA Long Context Reasoning (%) 0, GPQA Diamond (AA) 51.313, 1.50B active, Vintage 2026-05, Active size outside training range |
| lfm2.5-vl-3b | 1263 | Planner AA (includes proxies) 10, 3.12B active, Vintage 2026-08 |
| lfm3-1.7b | 1295 | AA v5 6, GPQA Diamond 63.37, Terminal-Bench 2.1 12.92, 1.73B active, Vintage 2026-10, Active size outside training range |
| lfm3-vl-2b | 1351 | AA v5 2 (clipped), 1.92B active, Vintage 2026-10, Active size outside training range |
| ling32-air | 1389 | AA v5 23, 5.50B active, Vintage 2026-11 |
| ling32-flash | 1420 | AA v5 33, 25.00B active, Vintage 2026-12, Month outside training range |
| mellum2.1-12b-a2.5b-thinking | 1307 | GPQA Diamond 64.6, Terminal-Bench 2.1 17.4, 2.50B active, Vintage 2026-09, Active size outside training range |
| mi7 | 1165 | Planner AA (includes proxies) 7 (clipped), Open LLM Leaderboard v2 19.225, 7.00B active, Vintage 2024-05 |
| mimo-v2.6-distill-qwen-9b | 1358 | Terminal-Bench 2.1 37.1, 9.41B active, Vintage 2026-09 |
| mimo-v2.6-flash-rl | 1437 | Terminal-Bench 2.1 87.6, 15.00B active, Vintage 2026-09 |
| mimo-v2.6-pro-rl | 1453 | Terminal-Bench 2.1 89.9 (clipped), 42.00B active, Vintage 2026-09 |
| minicpm5-15b-a2.5b | 1351 | AA v5 11, MMLU-Pro 83.5, 2.50B active, Vintage 2026-11, Active size outside training range |
| minimax-m3.1-flash | 1423 | Arena WebDev 1583, Arena Agent -0.05743, AA v5 29, AA Long Context Reasoning (%) 79.667, 23.00B active, Vintage 2026-10 |
| ms4 | 1374 | Planner AA (includes proxies) 19, AA v5 4, AA Long Context Reasoning (%) 49.667, GPQA Diamond (AA) 76.869, Terminal-Bench 2.1 (AA) 20.974, 6.50B active, Vintage 2026-01 |
| muse-spark-open-816b-a42b | 1428 | Arena WebDev 1523.5, AA v5 25, AA Long Context Reasoning (%) 78.333, GPQA Diamond (AA) 88.99, Terminal-Bench 2.1 (AA) 76.404, 42.00B active, Vintage 2026-09 |
| n14 | 1336 | Planner AA (includes proxies) 16, GPQA Diamond 71.2, AA Long Context Reasoning (%) 26.333, Terminal-Bench 2.1 (AA) 9.738, 14.00B active, Vintage 2025-10 |
| n3 | 1288 | Planner AA (includes proxies) 11, GPQA Diamond 53.4, AA Long Context Reasoning (%) 17, Terminal-Bench 2.1 (AA) 0 (clipped), 3.00B active, Vintage 2025-10 |
| n8 | 1323 | Planner AA (includes proxies) 15, GPQA Diamond 66.8, AA Long Context Reasoning (%) 25.667, Terminal-Bench 2.1 (AA) 4.12, 8.00B active, Vintage 2025-10 |
| nanbeige43-33b | 1422 | AA v5 20, GPQA Diamond 89.5, Terminal-Bench 2.1 80.9, 33.12B active, Vintage 2026-10 |
| nem3no | 1324 | Planner AA (includes proxies) 26, AA Long Context Reasoning (%) 39.667, GPQA Diamond (AA) 46.869, Terminal-Bench 2.1 (AA) 6.742, 3.00B active, Vintage 2026-04 |
| nemotron35-bolt-74b | 1383 | GPQA Diamond 86.43, Terminal-Bench 2.1 50.98, AA Long Context Reasoning (%) 69.667, 9.00B active, Vintage 2026-10 |
| north-mini-code-1-0 | 1355 | Planner AA (includes proxies) 37, AA v5 3 (clipped), AA Long Context Reasoning (%) 37.333, GPQA Diamond (AA) 75.657, Terminal-Bench 2.1 (AA) 35.581, 3.00B active, Vintage 2026-06 |
| q08 | 1260 | Planner AA (includes proxies) 11, MMLU-Pro 29.7, AA Long Context Reasoning (%) 9, GPQA Diamond (AA) 11.111 (clipped), Terminal-Bench 2.1 (AA) 0 (clipped), 0.75B active, Vintage 2026-02, Active size outside training range |
| q2 | 1301 | Planner AA (includes proxies) 16, GPQA Diamond 58.48, MMLU-Pro 55.3, AA Long Context Reasoning (%) 21, Terminal-Bench 2.1 (AA) 2.996 (clipped), 1.88B active, Vintage 2026-02, Active size outside training range |
| q4 | 1360 | Planner AA (includes proxies) 27, GPQA Diamond 76.2, MMLU-Pro 79.1, EQ-Bench 3 1091.8, AA Long Context Reasoning (%) 63, Terminal-Bench 2.1 (AA) 25.843, 4.21B active, Vintage 2026-02 |
| q9 | 1389 | Planner AA (includes proxies) 32, GPQA Diamond 81.7, Terminal-Bench 2.1 27, MMLU-Pro 82.5, AA Long Context Reasoning (%) 70, 8.95B active, Vintage 2026-02 |
| qwen38-2.4t-a95b | 1459 | Planner AA (includes proxies) 59 (clipped), GPQA Diamond 92, Creative Writing v3 1845.5, AA Long Context Reasoning (%) 80.333, Terminal-Bench 2.1 (AA) 82.022, 95.00B active, Vintage 2026-08 |
| qwen38-flash-next | 1418 | Arena WebDev 1625.5, Arena Agent -0.06465, Planner AA (includes proxies) 56, AA v5 28, GPQA Diamond 91.7, Terminal-Bench 2.1 85.8, LiveBench task mean 77.3, AA Long Context Reasoning (%) 79.667, 6.00B active, Vintage 2026-08 |
| qwen4-35b-a3b | 1392 | Arena WebDev 1565.2, Arena Agent -0.01694, AA v5 25, 3.00B active, Vintage 2026-12, Month outside training range |
| recursive-flint-40b-a2.5b | 1360 | Terminal-Bench 2.1 54.9, 2.50B active, Vintage 2026-10, Active size outside training range |
| ternary-bonsai-2-27b | 1403 | GPQA Diamond 85.8, Terminal-Bench 2.1 52.8, 27.78B active, Vintage 2026-09 |
| ternary-bonsai-2-2b | 1225 | GPQA Diamond 39.6 (clipped), 2.21B active, Vintage 2026-09, Active size outside training range |
| ternary-bonsai-2-4b | 1310 | GPQA Diamond 63.84, 4.54B active, Vintage 2026-09 |
| ternary-bonsai-2-9b | 1341 | GPQA Diamond 69.9, 9.41B active, Vintage 2026-09 |
| ternary-bonsai-2.5-27b | 1404 | GPQA Diamond 87.7, Terminal-Bench 2.1 60.1, 27.78B active, Vintage 2026-11 |
| tiny-aya-earth | 1280 | Planner AA (includes proxies) 8, 3.35B active, Vintage 2026-02 |
| tiny-aya-fire | 1280 | Planner AA (includes proxies) 8, 3.35B active, Vintage 2026-02 |
| tiny-aya-global | 1264 | Planner AA (includes proxies) 8, AA Long Context Reasoning (%) 0, GPQA Diamond (AA) 30.505 (clipped), 3.35B active, Vintage 2026-02 |
| tiny-aya-water | 1280 | Planner AA (includes proxies) 8, 3.35B active, Vintage 2026-02 |
| zaya1-8b | 1307 | Planner AA (includes proxies) 24, GPQA Diamond 71, MMLU-Pro 74.2, 0.76B active, Vintage 2026-05, Active size outside training range |
