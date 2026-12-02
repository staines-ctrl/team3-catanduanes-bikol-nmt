# Final capstone report — NOT INCLUDED AS FINAL

The prior report draft in the working packages is **outdated**: it describes an old split and lacks final metrics. Do not upload it unchanged.

Use the course DOCX template. Team 3: Sta. Ines, John Martin; Vargas, Vincent Anthony. Report file: `Team3_StaInes_Vargas_Capstone_Report.docx` (or PDF).

Insert these measured numbers from `results/`:
- Aligned corpus: train=1,072; validation=230; test=229 (total 1,531). Direct pairs: 2,144/460/458.
- Untuned ByT5 on 458 direct test pairs: BLEU=1.2878, chrF++=19.1786, TER=350.0642. This baseline hit generation cap on all examples.
- Selected 70/15/15 LoRA: BLEU=19.4060, chrF++=46.8118, TER=65.1476; Pandan→Virac=16.0209/45.0703/68.1505; Virac→Pandan=22.6681/48.5402/61.9987.
- Selected validation checkpoint: continuation epoch 3 (validation chrF++=48.0484).
- System measured benchmark: short 42 tokens 515.76ms, medium 82 tokens 596.58ms, long 170 tokens 537.83ms (5 runs each; mean; model loading excluded). Target under 300ms **not met**.
- 40-case error analysis provisional; 39 Other, 1 Morphological/prefix. Recheck classification before final claim.
- Real output/feedback: consult results/actual_api_feedback_evidence.json; confidence null (uncalibrated).

Required final sections: 1 Problem; 2 Data; 3 Method; 4 System; 5 Evaluation; 6 Documentation; 7 Reflection & AI disclosure; references; Appendices A/B/C.
