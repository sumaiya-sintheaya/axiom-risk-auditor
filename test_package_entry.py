"""Coverage for the installed src-layout entry point."""

def test_package_entry_point_prints_identity(capsys):
    from axiom_risk_auditor import main

    main()
    assert capsys.readouterr().out.splitlines() == [
        "AXIOM RISK AUDITOR",
        "Version 0.4.0",
    ]
