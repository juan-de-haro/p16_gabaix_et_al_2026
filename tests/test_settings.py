"""The sample dates come from settings.py only.

Two people with different .env files who build the same commit must get the
same data. So START_DATE and END_DATE are fixed in src/settings.py: config()
refuses an override from the environment or the command line, and no script
may read another date setting or take a date range as an argument.
"""

import re
from pathlib import Path

import pytest

import settings

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [*sorted((ROOT / "src").rglob("*.py")), ROOT / "dodo.py"]

# A date or range read through config(), such as config("JKP_START").
DATE_CONFIG = re.compile(r'config\(\s*["\'](\w*(START|END|DATE|YEAR|QUARTER)\w*)["\']')
# A date-range option, such as --start, --end-date or --JKP_START=2005-03-31.
DATE_OPTION = re.compile(r'["\']--(\w*[-_])?(start|end)([-_]\w*)?["\'=]', re.IGNORECASE)


@pytest.mark.parametrize("name", ["START_DATE", "END_DATE"])
def test_environment_cannot_change_the_sample(monkeypatch, name):
    monkeypatch.setenv(name, "1990-01-01")
    with pytest.raises(ValueError, match="fixed in src/settings.py"):
        settings.config(name)


@pytest.mark.parametrize("name", ["START_DATE", "END_DATE"])
def test_command_line_cannot_change_the_sample(name):
    with pytest.raises(ValueError, match="fixed in src/settings.py"):
        settings.config(name, cli_vars={name: "1990-01-01"})


def test_no_script_reads_dates_from_anywhere_else():
    found = []
    for path in SCRIPTS:
        if path.name == "settings.py":
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            match = DATE_CONFIG.search(line)
            if (match and match.group(1) not in ("START_DATE", "END_DATE")) or (
                DATE_OPTION.search(line)
            ):
                found.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert not found, "Dates must come from settings.py:\n" + "\n".join(found)


# ---------------------------------------------------------------- periods


def test_the_periods_of_the_report():
    from settings import PERIODS

    assert PERIODS["replication"]["quarters"] == ("2005Q1", "2022Q4")
    assert PERIODS["replication"]["cross_section"] == "2022Q4"
    assert PERIODS["update"]["quarters"] == ("2023Q1", "2025Q4")
    assert PERIODS["update"]["cross_section"] == "2025Q4"


def test_in_period():
    from settings import in_period

    assert in_period("2005Q1", "replication") and in_period("2022Q4", "replication")
    assert not in_period("2004Q4", "replication")
    assert not in_period("2023Q1", "replication")
    assert in_period("2023Q1", "update") and in_period("2025Q4", "update")
    assert not in_period("2026Q1", "update")


def test_output_name_adds_the_suffix_of_the_period():
    from settings import output_name

    assert output_name("figure09_return_comovement", "replication") == (
        "figure09_return_comovement"
    )
    assert output_name("figure09_return_comovement", "update") == (
        "figure09_return_comovement_update"
    )


def test_output_folders_include_the_update():
    from settings import PAPER_FIGURES, PAPER_TABLES, output_folders

    names = {folder.name for folder in output_folders()}
    for name in PAPER_FIGURES + PAPER_TABLES:
        assert name in names and f"{name}_update" in names
