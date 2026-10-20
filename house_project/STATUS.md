# Project status

## Progress

| Task | Owner | Evidence / status |
|---|---|---|
| Data audit, duplicate screening, five folds, mean baseline | Zihao; Yijie reviews | 8000 train, 3000 test; original audit reports zero corrupt images; 18 duplicate pairs (6 exact, 11 cross-split); 7995 training groups; five folds of 1600 |
| ResNet-50 + Ridge | Zihao | Cached 2048-dimensional features/IDs; OOF MSE 119566.596431, versus mean baseline 156686.944041 |
| ResNet Ridge/MLP comparison | Zihao | Completed; MLP primary MSE 122824.027421; all three seeds worse; expanded grid unchanged |
| Independent duplicate and result review | Yijie | Not completed; retain candidate images and folds_provisional.csv for review |
| DINOv2 + Ridge | Yijie | Results received; historical OOF MSE 93953.761616; training cache received from commit 88be3ce and checksum verified |
| DINOv2 Ridge/MLP comparison | Zihao | Completed 13 Oct; matched Ridge MSE 93953.762967, primary MLP 92708.803720; all three seeds improve modestly; descriptive uncertainty interval includes zero |
| Flip averaging, ensemble and original/log targets | Yijie; Zihao reviews | Flip averaging and fixed Ridge ensembles are recorded on Yijie's separate branch; original/log-target comparison and branch integration still require checking |
| Full-data baseline / final selection / Kaggle | Zihao baseline; Yijie final selection, Zihao verifies | Mean, ResNet Ridge, DINOv2 MLP and DINOv2 Ridge candidate CSVs prepared. A team screenshot shows two completed Kaggle submissions with public scores 87391.06489 and 89065.58250; the exact file-to-score mapping and team receipt have not been checked. Final model selection remains open |
| IEEE report, final package, peer assessment | Both | Not completed |

Prices: thousand USD; training mean 720.648, median 639.9, range 195–2000. All labels are finite positive values; original labels are retained for duplicate photographs. Full original extraction/Ridge reproduction has not been independently rerun. MLP execution, checkpoints and fold-zero refit were verified. Duplicate detection may miss different views of the same house.

## Required submissions

- Kaggle: own-model test predictions, imageid/price columns, thousand USD; student-email account and team name using both student IDs.
- Canvas Code: model/experiment code, the test predictions, runnable README, configuration/dependencies and necessary reproduction files; exclude supplied train/test images and the raw ZIP.
- Canvas Report: IEEE conference PDF, at most four A4 content pages; references may extend to page five.
- Plan: 2 marks, due 4 Oct; completed DOCX exists, submission reported but receipt not checked. Writing 5, method/justification 10, experimentation/evaluation 10, Kaggle 3: total 30. Individual assessments also required.
- Resource limits: no task/dataset-trained pretrained models, extra original SoCal images/metadata, pretrained MLLMs, test training or label lookup.
- Deadline: 25 Oct 2026, 23:59; PDF does not specify timezone. LMS updates, exact submission limit, Zihao's student ID, team/group registration and receipt remain unverified.

## Next actions

Record the exact submission file, checksum, account/team and public score for each Kaggle entry. Complete independent review and branch integration, then integrate genuine comparisons and error analysis into the report and test the final reproduction workflow. Clipping is a candidate trained-fold-bound transformation, not a replacement for the original Ridge score. Use WeChat to coordinate shared documentation before merging.

Official PDF and signed-text plan remain in ../docs/. The current experimental source revision follows the recorded runs; original sources and removed internal files remain in Git history and ../backups/cleanup_20261008.zip. No numerical results were changed during cleanup. Keep development records out of the final package unless required by its execution workflow. Institutional assistance/disclosure information is recorded separately in ../docs/ASSISTANCE_RECORD.md.
