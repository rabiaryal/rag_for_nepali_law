# Routing eval (gpt-4o-mini)

- route accuracy: **17/17 = 1.000**
  - chitchat: 4/4
  - law_lookup: 3/3
  - multi_doc: 4/4
  - out_of_scope: 6/6
- answerable golden questions wrongly refused by router: **0/114**
- doc-filter safety (gold law inside filter): **66/66** = 1.000
- section-ref hits (extracted section is a gold section): **1/1** = 1.000
- router tokens on probes: 4084 in / 448 out; mean routing latency 1080 ms

## Misses
none

## Confusion (expected -> predicted)
- chitchat -> chitchat: 4
- law_lookup -> law_lookup: 3
- multi_doc -> multi_doc: 4
- out_of_scope -> out_of_scope: 6
