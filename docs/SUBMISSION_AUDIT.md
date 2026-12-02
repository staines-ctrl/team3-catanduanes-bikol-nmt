# Team 3 final-submission audit (2026-12-02)

## Ready / evidence available
- Clean train/validation/test (70.0196% / 15.0229% / 14.9575% aligned records); seed 42 and `Block` grouping.
- Final Colab T4 notebook and actual training manifest.
- Untuned vs LoRA held-out BLEU, chrF++, TER and full model predictions.
- Real-model FastAPI and two screenshot demonstrations, with SQLite feedback verified through evidence JSON.
- Latency results, which exceed the instructor's 300 ms benchmark target in the systematic test.
- 40 candidate error-analysis cases; all categories are **provisional** and not independently language-verified.

## Required checks still open
1. **Report**: previously written capstone draft uses old split and omits the final test results. Update to 2,000–2,500 words and use all 7 instructor template sections; include appendix A/B/C. Submit it separately to LMS.
2. **Model publication**: verify saved adapter provenance and attach ZIP to a release or Hugging Face; link from README and report.
3. **Permissions/privacy**: confirm corpus contributors agreed to public sharing, and manually review all text for names/sensitive information. Regex scans are insufficient.
4. **Reproducibility**: verify `train.py` and `main.py` on a clean environment/Colab and document actual commands/results. The notebook is the historical authoritative run.
5. **Human/linguistic error analysis**: check 40 provisional classifications; mark uncertainty and explain the added Other category. Do not claim native-speaker verification.
6. **Application UI evidence**: test Copy button and obtain feedback UI confirmation screenshot if required.
7. **Actual git history**: do not manufacture past commits. After upload, record genuine commits and include Appendix B.
8. **Metadata**: course section, instructor, member IDs, repository URL, actual date/word count, AI disclosures, permissions.
9. **Deadline**: template contains placeholder `[ENTER DATE AND TIME HERE]`; verify in LMS.

## Template naming for group
`Team3_StaInes_Vargas_Capstone_Report.docx` (group name first and surnames in alphabetical order; confirm punctuation accepted by instructor).

The original instructions say there are four parts, yet the table lists three named deliverables. Follow all named obligations and ask instructor about any missing fourth.
