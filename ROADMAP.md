# Development roadmap

This is a planned-work list, not a claim of shipped functionality.

**Current source edition:** v0.4.0; see [release notes](RELEASE_NOTES_v0.4.0.md) for historical project milestones. Public analytical and synthetic studies: [research catalog](research/).

## Priority 1 — public reproducibility
- [ ] Verify full locked CI and attach revision-specific coverage evidence.
- [ ] Publish and browser-test the staged standalone synthetic risk explorer (90 precomputed scenarios, verified numerical and JS logic); separately provide a tested synthetic mode for the original Streamlit dashboard.
- [ ] Run clean Streamlit smoke test and confirm logged-out public deployment.
- [ ] Record silent 62–90 second demonstration from tested release; capture feature screenshots.

## Priority 2 — research and engineering
- [ ] Complete Jupyter notebook execution in a documented kernel; publish additional research questions with executable evidence.
- [ ] Gradually migrate root engine modules into a tested importable package while preserving current dashboard compatibility.
- [ ] Publish version-specific architecture, API and validation changes alongside future releases.
- [ ] Invite independent replication and track reviewer findings.

## Priority 3 — distribution
- [ ] Link verified research notes to corresponding Axiom and Anomaly articles.
- [ ] Validate public LinkedIn, GitHub and Streamlit entry points.
