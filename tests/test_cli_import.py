def test_cli_imports_on_supported_python() -> None:
    from citation_intent.cli import _parser

    parser = _parser()
    assert parser.prog == "citation-revision"
    assert parser.parse_args(["make-splits"]).seeds == [42, 123]
