# Official requirements and evidence mapping

Sources reviewed: COMP90086_2026_Project.pdf (five pages) and the completed COMP90086_project_plan.docx. The completed template contains both members' names, signature text and dates; it is not an LMS submission receipt. A separate blank template, LMS updates and full competition rules were not supplied. Status below incorporates the completed ResNet MLP comparison.

| Requirement / PDF source | Required evidence | Current status |
|---|---|---|
| Project plan: 2 marks, due 4 Oct (p4) | Agreed responsibilities and estimated dates | DOCX exists; submission reported by user, receipt not checked |
| Writing and organization: 5 marks (p3–4) | IEEE conference PDF, at most four A4 content pages; references may extend to page five | Final report not completed |
| Method and justification: 10 marks (p1, p3–4) | Original method, correct implementation and CV-based design rationale | Mean, ResNet+Ridge and ResNet+MLP implemented; original full extraction/Ridge workflow not independently rerun |
| Experiments and evaluation: 10 marks (p3–4) | Comparative evaluation, error analysis and supported conclusions | Nested Ridge/MLP comparison, conditional seed stability and validation error analysis completed; DINOv2 and final integrated evaluation unfinished |
| Kaggle: 3 marks (p2, p4) | Predictions from the team's own model, reasonably above a simple baseline | No submission; OOF gains do not establish Kaggle marks |
| Data and metric (p2) | Prices in thousand USD; MSE; imageid and price columns | Original sample_solution.csv format checked; final predictions not generated |
| Prohibited resources (p2) | No task/dataset-pretrained models, additional original SoCal data, pretrained MLLMs, test training or label lookup | ImageNet feature record and training-only regression code inspected; historical weight checksum unavailable |
| Accounts/team (p2–3) | Student-email registration, team name using only both student IDs, Canvas group registration | Not checked; Yijie's ID is 1393738; Zihao's ID not supplied |
| Canvas code package (p3) | Model code, test predictions, README and reproduction files; exclude supplied images | Final package not assembled |
| Deadline (p1) | 25 Oct 2026, 11:59 pm | PDF does not specify timezone; LMS confirmation needed |
| Originality and competition limits (p5) | Own-model predictions and compliance with daily submission limit | No competition submission; numerical limit not supplied |
| Individual assessments (p4) | Self-assessment and teammate assessment | Not completed |

The three report categories total 25 marks. Together with the two-mark plan and three-mark Kaggle component, the grading table totals 30. Preserve the distinction between these components; any official LMS clarification takes precedence.

## AI assistance

The PDF's permission to use libraries and pretrained features does not itself specify generative-AI policy. The user explicitly confirmed full AI permission on 2026-10-08 and authorized the MLP implementation and evaluation. The formal policy/disclosure text was not supplied. Keep the assistance record and follow the course's final disclosure requirements.

## Team choices and review recommendations

Fixed group-aware five-fold validation, nested tuning, repeated stochastic runs, DINOv2, MLP, flip averaging, ensembles and log-price comparisons are team design choices, not additional prescribed models. The course requires evaluation and error analysis but does not mandate these particular methods or five-fold CV.

Review recommendations include preserving run configurations, scores and historical source evidence, conducting teammate review, and avoiding overwriting previous runs. Historical hashes describe run-time files, not a requirement to freeze editable documents forever.

## Which documents are submitted?

The code package must include a README explaining how to run the code, model code, Kaggle-format test predictions and files necessary to reproduce the results. The separate final report must be an IEEE conference-style PDF within the page limit.

experiments/resnet_mlp/EXPERIMENT_REPORT.md is a supporting experiment note; its relevant material should be integrated into the final report. REVIEW.md is an internal audit record, not a separately required submission. Neither substitutes for the final PDF. Protocols and historical snapshots support traceability and may accompany the code when required by its verification workflow; they do not create additional official deliverables or extra report pages.
