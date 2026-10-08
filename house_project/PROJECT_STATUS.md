# Project handover status

This English revision includes the 2026-10-07 handover and completed 2026-10-08 ResNet MLP comparison. Original handover documents remain in the backup and Git history. Responsibilities are unchanged.

## Completed work and evidence

| Item | Evidence | Verified scope |
|---|---|---|
| 8000 train / 3000 test; valid positive prices | Original ZIP, image_inventory.csv, audit_summary.json | CRC, filenames and labels checked; 11,000 decoded/zero corrupt is the original audit result, not a repeated decode |
| 18 duplicate candidates: 6 exact, 11 cross-split | duplicate_candidates.csv, duplicate_review.jpg | Counts/indices checked; original visual review recorded; teammate review outstanding |
| Five folds of 1600; 7995 training groups | folds.csv, folds_provisional.csv | Same-group/same-fold and raw ID/label alignment checked; both fold files identical |
| Mean OOF MSE 156686.944041 | mean_baseline_oof.csv, mean_baseline_folds.csv | Recomputed; predictions equal the other four folds' mean |
| ResNet features: train 8000x2048, test 3000x2048 | NPY arrays and matching ID CSVs | Float32, finite, aligned; original 15 result files match backup |
| Ridge OOF MSE 119566.596431; 23.6908% improvement | ridge_oof.csv, fold results, summary | Aggregate/fold scores recomputed; nested 5/3-fold Pipeline inspected; not retrained during handover |
| MLP comparison | experiments/resnet_mlp/; results/resnet_mlp/ | Five outer folds, three seeds, regularization-range check and validation error analysis completed; MLP worse than Ridge |
| Original artifact preservation | backups/COMP90086_phase1_results.zip | CRC passed; original source and results retained |
| Original paths/syntax | audit.py, resnet_ridge.py, verify_existing.py | ../upload/ changed to ../data/; checks executed |
| Full original reproduction | Original requirements/environment record | Not verified; original Python/hardware/logs/weight checksum missing |

All scores are validation MSE in (thousand USD)^2. Mean/Ridge fold-MSE sample SDs are 2438.235801 and 3455.902964; they are not seed-stability estimates. The initial Ridge search's complete logs were not supplied. Retain original labels even for identical photos with different prices.

## Yijie's handover

Privately share the complete project layout, official documents, raw ZIP if not already available, original backup, all original result files and MLP experiment files. Git excludes images, ZIPs, features and weights; these require separate restricted sharing or reproduction. This full private handover is not the final Canvas code package.

Yijie should independently inspect and record decisions for all 18 candidate pairs, verify group/fold and feature/ID alignment, and recalculate mean/Ridge OOF MSE. Automated checks do not replace teammate review. Record disagreements without silently changing labels or folds.

## Responsibilities and original timeline

| Owner | Task / planned dates | Comparison conditions |
|---|---|---|
| Yijie Wang, 1393738 | Independent review; DINOv2 ViT-B/14 + Ridge, 5–10 Oct | Same folds, original units and nested protocol; check allowed resources |
| Zihao Luo | Ridge versus small MLP, 10–15 Oct | ResNet comparison completed early on 8 Oct; extend to DINOv2 only if subsequently justified |
| Yijie | Flip averaging/ensemble, 10–15 Oct; original/log targets, 12–16 Oct, reviewed by Zihao | Separate controlled changes; train-only calibration; original-unit MSE |
| Both | Stability and error analysis, 16–19 Oct | Price-band bias and validation cases; distinguish evidence from hypotheses |
| Zihao / Yijie | Methods / evaluation report sections, 17–21 Oct | Describe implemented methods and genuine results |
| Yijie leads, Zihao verifies | Final fit/test predictions/Kaggle, 20–22 Oct | Validation-based selection, traceable predictions; members perform submissions |
| Zihao leads, Yijie verifies; both | Reproduction files, 20–22 Oct; final review/Canvas, 22–23 Oct | Exclude raw images/ZIP; check execution, IEEE pages and consistency |

Communicate through WeChat, with Tuesday/Friday evening meetings and shared decision records as planned. No responsibilities were reassigned. Zihao's first two research tasks are complete, but the original data-plan row also included a baseline Kaggle submission, which has not occurred.

## Outstanding deliverables and missing information

The final full-data model, Kaggle-format predictions, report PDF, final package, Kaggle/Canvas submissions and individual assessments are incomplete. DINOv2 and independent duplicate review remain Yijie's tasks.

LMS updates, numerical daily submission limit and deadline timezone were not supplied. The PDF deadline is 25 Oct 2026 at 23:59 without a stated timezone. Zihao's student ID, account/team/group registration and plan receipt are not verified. No rules are accepted or signatures provided on the members' behalf.

AI permission was unconfirmed at the initial handover; the user confirmed full permission on 8 Oct. Keep the assistance record and follow official disclosure requirements. Original environment availability, hardware, training cost and initial search logs remain unverified; the separate MLP environment and execution are recorded.

## Organization and Git record

Official PDF/DOCX were moved to docs/, the raw ZIP to data/, the original artifact ZIP to backups/, and house_project was moved intact. Unknown .DS_Store files were retained locally. Original results were preserved; the two input paths were corrected and read-only verification was added.

An independent Git repository was created within COMP90086_Project, leaving the parent repository untouched. Existing work was pushed to main. MLP work was committed on zihao/resnet-mlp. This English revision changes shared documentation at the user's request, so coordinate those documentation changes with Yijie during merging; labels, folds and numerical results are unchanged.
