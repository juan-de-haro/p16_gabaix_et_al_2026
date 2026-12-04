"""Load project configurations from .env files or from the command line.

Provides easy access to paths and credentials used in the project.
Meant to be used as an imported module.

If `settings.py` is run on its own, it will create the appropriate
directories.

For information about the rationale behind decouple and this module,
see https://pypi.org/project/python-decouple/

Note that decouple mentions that it will help to ensure that
the project has "only one configuration module to rule all your instances."
This is achieved by putting all the configuration into the `.env` file.
You can have different sets of variables for difference instances,
such as `.env.development` or `.env.production`. You would only
need to copy over the settings from one into `.env` to switch
over to the other configuration, for example.


Example
-------
Create a file called `myexample.py` with the following content:
```
from settings import config
DATA_DIR = config("DATA_DIR")

print(f"Using DATA_DIR: {DATA_DIR}")
```
and run
```
>>> python myexample.py --DATA_DIR=/path/to/data
/path/to/data
```
and compare to
```
>>> export DATA_DIR=/path/to/other
>>> python myexample.py
/path/to/other
```

"""

import sys
from datetime import datetime
from pathlib import Path
from platform import system

from decouple import config as _config


def find_all_caps_cli_vars(argv=sys.argv):
    """Find all command line arguments that are all caps.

    Find all command line arguments that are all caps and defined
    with a long option, for example, --DATA_DIR or --MANUAL_DATA_DIR.
    When that option is found, the value of the option is returned.

    For example, if the command line is:
    ```
    python settings.py --DATA_DIR=/path/to/data --MANUAL_DATA_DIR=/path/to/manual_data
    ```
    Then the function will return:
    ```
    {'DATA_DIR': '/path/to/data', 'MANUAL_DATA_DIR': '/path/to/manual_data'}
    ```

    For example:
    ```
    >>> argv = [
        '/opt/homebrew/Caskroom/mambaforge/base/envs/ftsf/lib/python3.12/site-packages/ipykernel_launcher.py',
        '--f=/Users/jbejarano/Library/Jupyter/runtime/kernel-v37ea18e94713e364855d5610175b766ee99909eab.json',
        '--DATA_DIR=/path/to/data',
        '--MANUAL_DATA_DIR=/path/to/manual_data'
    ]
    >>> cli_vars = find_all_caps_cli_vars(argv)
    >>> cli_vars
    {'DATA_DIR': '/path/to/data', 'MANUAL_DATA_DIR': '/path/to/manual_data'}
    ```
    """
    result = {}
    i = 0
    while i < len(argv):
        arg = argv[i]
        # doit accepts bare NAME=value overrides as well.
        if arg.partition("=")[0] in ("START_DATE", "END_DATE") and "=" in arg:
            name, value = arg.split("=", 1)
            result[name] = value
        # Handle --VAR=value format
        elif arg.startswith("--") and "=" in arg and arg[2:].split("=")[0].isupper():
            var_name, value = arg[2:].split("=", 1)
            result[var_name] = value
        # Handle --VAR value format (where value is the next argument)
        elif arg.startswith("--") and arg[2:].isupper() and i + 1 < len(argv):
            var_name = arg[2:]
            value = argv[i + 1]
            # Only use this value if it doesn't look like another option
            if not value.startswith("--"):
                result[var_name] = value
                i += 1  # Skip the next argument since we used it as a value
        i += 1
    return result


cli_vars = find_all_caps_cli_vars()

########################################################
## Define defaults
########################################################
defaults = {}

# Absolute path to root directory of the project
if "BASE_DIR" in cli_vars:
    defaults["BASE_DIR"] = Path(cli_vars["BASE_DIR"])
else:
    defaults["BASE_DIR"] = Path(__file__).absolute().parent.parent


# OS type
def get_os():
    os_name = system()
    if os_name == "Windows":
        return "windows"
    elif os_name == "Darwin":
        return "nix"
    elif os_name == "Linux":
        return "nix"
    else:
        return "unknown"


if "OS_TYPE" in cli_vars:
    defaults["OS_TYPE"] = cli_vars["OS_TYPE"]
else:
    defaults["OS_TYPE"] = get_os()


## Stata executable
def get_stata_exe():
    """Get the name of the Stata executable based on the OS type."""
    if defaults["OS_TYPE"] == "windows":
        return "StataMP-64.exe"
    elif defaults["OS_TYPE"] == "nix":
        return "stata-mp"
    else:
        raise ValueError("Unknown OS type")


if "STATA_EXE" in cli_vars:
    defaults["STATA_EXE"] = cli_vars["STATA_EXE"]
else:
    defaults["STATA_EXE"] = get_stata_exe()

########################################################
## Sample period (fixed, version controlled)
########################################################
# The sample period defines which data the whole pipeline builds, so it is fixed
# here, under version control, so every collaborator builds the same sample.
# It CANNOT be set from `.env`, environment variables, or the command line:
# `config()` raises an error if it finds an override. To change the sample,
# edit these two lines and commit the change.
# S12 builds each covered quarter; downstream pilot tasks can select a quarter.
FIXED_SETTINGS = {
    "START_DATE": datetime(2022, 1, 1),
    "END_DATE": datetime(2022, 12, 31),
}


def _reject_override(var_name, cli_vars):
    """Raise if a fixed setting is also defined outside settings.py."""
    sources = []
    if var_name in cli_vars:
        sources.append(f"command line (--{var_name})")
    env_sentinel = object()
    if _config(var_name, default=env_sentinel) is not env_sentinel:
        sources.append("environment variable or .env file")
    if sources:
        raise ValueError(
            f"'{var_name}' is fixed in src/settings.py (FIXED_SETTINGS) and "
            f"cannot be overridden, but it is also set in: {', '.join(sources)}. "
            f"Remove it from there. To change the sample period, edit "
            f"FIXED_SETTINGS in src/settings.py and commit the change."
        )


# The paper's single cross section: the quarter of everything the paper reports
# for one quarter only, not averaged over 2005Q1-2022Q4. These are the text-based
# embeddings (Section 5.2, Appendix D.2: "as of 2022.Q4"), Figure 4, Figure 7 and
# Table 2 ("a single cross section in 2022.Q4"), and the managed portfolio
# benchmark, Figure 12 ("The sample period is 2022.Q4").
# It is fixed apart from the sample period on purpose: when END_DATE moves past
# 2022, these outputs still use 2022Q4, so they can be compared with the paper.
# The sample (START_DATE to END_DATE) must include it. A plain constant, not a
# config() variable, so neither .env nor the command line can change it.
PAPER_CROSS_SECTION_QUARTER = "2022Q4"

# The paper's quarterly sample period, 2005Q1 to 2022Q4: the period of every
# result the paper averages over quarters, such as the return comovement
# benchmark of Figures 9-11 ("The quarterly sample period is 2005.Q1 to
# 2022.Q4"). Those figures average over the quarters of this period that are in
# the sample, so they stay comparable with the paper when START_DATE and
# END_DATE move. A plain constant, like PAPER_CROSS_SECTION_QUARTER.
PAPER_SAMPLE_QUARTERS = ("2005Q1", "2022Q4")

# The figures and tables of the paper that we replicate. Each one has its own
# folder, OUTPUT_DIR/figures/<name>/ or OUTPUT_DIR/tables/<name>/, created by
# create_directories() (`doit config`). The script of each one writes its files
# there, named <name>.png, <name>.csv, ...
PAPER_FIGURES = (
    "figure03_rs_variance_explained",
    "figure04_variance_explained_chars_text",
    "figure05_relative_valuation",
    "figure06_relative_valuation_emb_plus_chars",
    "figure07_relative_valuation_text",
    "figure09_return_comovement",
    "figure10_return_comovement_emb_plus_chars",
    "figure11_return_comovement_high_dim",
    "figure12_managed_portfolio",
    "figure13_managed_portfolio_high_dim",
)
PAPER_TABLES = ("table02_openai_nearest_firms",)


## File paths
def if_relative_make_abs(path):
    """If a relative path is given, make it absolute, assuming
    that it is relative to the project root directory (BASE_DIR)

    Example
    -------
    ```
    >>> if_relative_make_abs(Path('_data'))
    WindowsPath('C:/Users/jdoe/GitRepositories/cookiecutter_chartbook/_data')

    >>> if_relative_make_abs(
    ...     Path("C:/Users/jdoe/GitRepositories/cookiecutter_chartbook/_output")
    ... )
    WindowsPath('C:/Users/jdoe/GitRepositories/cookiecutter_chartbook/_output')
    ```
    """
    path = Path(path)
    if path.is_absolute():
        abs_path = path.resolve()
    else:
        abs_path = (defaults["BASE_DIR"] / path).resolve()
    return abs_path


defaults = {
    "DATA_DIR": if_relative_make_abs(Path("_data")),
    "MANUAL_DATA_DIR": if_relative_make_abs(Path("data_manual")),
    "OUTPUT_DIR": if_relative_make_abs(Path("_output")),
    **defaults,
}


def config(
    var_name,
    default=None,
    cast=None,
    settings_py_defaults=defaults,
    cli_vars=cli_vars,
    convert_dir_vars_to_abs_path=True,
):
    """Config defines a variable that can be used in the project.

    Variables in FIXED_SETTINGS (the sample period) always come from
    settings.py; defining them anywhere else is an error.

    Other variables follow an order of precedence:
    1. Command line arguments
    2. Environment variables
    3. Settings.py file
    4. Defaults defined in-line in the local file
    5. Error
    """

    # 0. Fixed settings: only settings.py may define them
    if var_name in FIXED_SETTINGS:
        _reject_override(var_name, cli_vars)
        value = FIXED_SETTINGS[var_name]
        return cast(value) if cast is not None else value

    # 1. Command line arguments (highest priority)
    if var_name in cli_vars and cli_vars[var_name] is not None:
        value = cli_vars[var_name]
        # Apply cast if provided
        if cast is not None:
            value = cast(value)
        if "DIR" in var_name and convert_dir_vars_to_abs_path:
            value = if_relative_make_abs(Path(value))
        return value

    # 2. Environment variables through decouple
    # Use decouple but with a sentinel default to detect if it was found
    env_sentinel = object()
    env_value = _config(var_name, default=env_sentinel)
    if env_value is not env_sentinel:
        # Found in environment
        if cast is not None:
            env_value = cast(env_value)
        if "DIR" in var_name and convert_dir_vars_to_abs_path:
            env_value = if_relative_make_abs(Path(env_value))
        return env_value

    # 3. Settings.py defaults dictionary
    if var_name in defaults:
        default_value = defaults[var_name]
        # If default_value is directly usable (not a dict with metadata)
        if cast is not None:
            default_value = cast(default_value)
        return default_value

    # 4. Use the default value provided in the local file. Error if not found
    try:
        return _config(var_name, default=default, cast=cast)
    except Exception as e:
        raise ValueError(
            f"Configuration variable '{var_name}' is not defined. "
            f"Please set it via:\n"
            f"  1. Command line: --{var_name}=value\n"
            f"  2. Environment variable: export {var_name}=value\n"
            f"  3. .env file: {var_name}=value\n"
            f"Original error: {e}"
        ) from e


def output_folders():
    """The folder of each figure and table of the paper, in OUTPUT_DIR."""
    output_dir = config("OUTPUT_DIR")
    return [output_dir / "figures" / name for name in PAPER_FIGURES] + [
        output_dir / "tables" / name for name in PAPER_TABLES
    ]


def create_directories():
    config("DATA_DIR").mkdir(parents=True, exist_ok=True)
    config("OUTPUT_DIR").mkdir(parents=True, exist_ok=True)
    for folder in output_folders():
        folder.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    create_directories()
