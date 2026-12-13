# Interview guide

1. **What is MLOps?** Reproducible training, validation, registration, serving and monitoring with controlled change.
2. **Why champion/challenger?** Compare a candidate against a stable incumbent before change.
3. **What is the gate?** Validation AUC must improve by 0.005 and Brier must not worsen; human approval remains required.
4. **Why not select on test?** It would bias the final estimate through repeated selection.
5. **Why did the challenger fail?** Its validation AUC was lower and Brier higher in this simulation.
6. **What is PSI?** Sum of (current-reference) times log(current/reference) proportions across fixed bins.
7. **Does drift imply failure?** No; investigate data quality, mix and labelled outcomes.
8. **Why Brier?** Mean squared probability error measures probabilistic accuracy.
9. **Why MLflow?** Track metrics, artifacts and versioned model lineage.
10. **Registry versus tracking?** Registry manages versions; tracking records experiments and runs.
11. **How is promotion controlled?** Versions are pending; no automatic alias or deployment change.
12. **How would rollback work?** Restore a previously approved immutable version and verify serving compatibility.
13. **Why FastAPI?** Typed request validation and a documented local scoring interface.
14. **What if the model is missing?** Return HTTP 503; do not invent a prediction.
15. **Why Docker?** Package runtime dependencies consistently; non-root reduces privileges.
16. **How is leakage prevented?** Independent seeded cohorts; gate uses validation only.
17. **What about delayed labels?** Monitor features immediately and outcome metrics once labels mature.
18. **What is model risk?** Potential adverse consequences of incorrect models or inappropriate use.
19. **How would you validate independently?** Reproduce data, assumptions, code, metrics, sensitivity and limitations with independent reviewers.
20. **What is unfinished?** MLflow/Docker execution verification, authenticated approvals, real data validation and production controls.

Practice: reproduce the baseline, change the simulated shift, explain why PSI changes, and exercise invalid API requests. Describe this as an AI-assisted educational project, not employer production experience.
