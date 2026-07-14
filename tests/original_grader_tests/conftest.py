def pytest_addoption(parser):
    parser.addoption(
        "--submission",
        action="store",
        default=".",
        help="Path to submission directory",
    )
