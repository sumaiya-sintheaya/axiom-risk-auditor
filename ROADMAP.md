# Development roadmap

This is a planned-work list, not a claim of shipped functionality.

**Current source edition:** v0.4.0; see [release notes](RELEASE_NOTES_v0.4.0.md) for historical project milestones. Public analytical and synthetic studies: [research catalog](research/).

## Priority 1 — public reproducibility
- [x] Verify deployment PR CI and attach revision-specific coverage evidence ([PR #6 run](https://github.com/sumaiya-sintheaya/axiom-risk-auditor/actions/runs/51919750531)).
- [x] Publish and browser-test the separate static explorer (90 precomputed scenarios); provide full-engine synthetic mode for the original Streamlit dashboard.
- [x] Verify deployed Streamlit smoke paths and signed-out access (project-owner verification; see [scope](docs/public-deployment.md)).
- [x] Capture feature screenshots and assemble the [dashboard gallery](docs/screenshots.md).
- [x] Record and locally validate the [silent dashboard walkthrough](assets/demo/README.md).
- [ ] Verify public GitHub media playback and direct download after merge.

## Priority 2 — research and engineering
- [ ] Complete Jupyter notebook execution in a documented kernel; publish additional research questions with executable evidence.
- [ ] Gradually migrate root engine modules into a tested importable package while preserving current dashboard compatibility.
- [ ] Publish version-specific architecture, API and validation changes alongside future releases.
- [ ] Invite independent replication and track reviewer findings.

## Priority 3 — distribution
- [ ] Link verified research notes to corresponding Axiom and Anomaly articles.
- [ ] Validate public LinkedIn, GitHub and Streamlit entry points.
