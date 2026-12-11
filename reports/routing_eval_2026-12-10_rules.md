# Routing eval (rules-only)

- route accuracy: **6/17 = 0.353**
  - chitchat: 3/4
  - law_lookup: 3/3
  - multi_doc: 0/4
  - out_of_scope: 0/6
- answerable golden questions wrongly refused by router: **0/114**
- doc-filter safety (gold law inside filter): **66/66** = 1.000
- section-ref hits (extracted section is a gold section): **1/1** = 1.000
- router tokens on probes: 0 in / 0 out; mean routing latency 0 ms

## Misses
- "Hello, who are you?": expected chitchat, got law_lookup
- "What is the weather in Kathmandu today?": expected out_of_scope, got law_lookup
- "Who won the 2022 FIFA World Cup?": expected out_of_scope, got law_lookup
- "Write a Python function to reverse a string": expected out_of_scope, got law_lookup
- "What are the tax laws in the United States?": expected out_of_scope, got law_lookup
- "आजको सुनको भाउ कति छ?": expected out_of_scope, got law_lookup
- "Recommend a good restaurant in Pokhara": expected out_of_scope, got law_lookup
- "Compare the rights of workers under the Labour Act with the rights of consumers under the Consumer Protection Act": expected multi_doc, got law_lookup
- "What does the Constitution say about the right to information, and how does the RTI Act implement it?": expected multi_doc, got law_lookup
- "संविधानमा गोपनीयताको हक के छ र विद्युतीय कारोबार ऐनले डेटा सुरक्षाको बारेमा के भन्छ?": expected multi_doc, got law_lookup
- "Which laws govern both online fraud and consumer refunds in Nepal?": expected multi_doc, got law_lookup

## Confusion (expected -> predicted)
- chitchat -> chitchat: 3
- chitchat -> law_lookup: 1
- law_lookup -> law_lookup: 3
- multi_doc -> law_lookup: 4
- out_of_scope -> law_lookup: 6
