"""Version menu of the documentation site (used by .github/workflows/docs.yml).

    python .github/version_menu.py <conf.py> stable|dev|<version>    append the menu settings to a conf.py
    python .github/version_menu.py --json <versions.json>  write the list of versions

The site has the released version at its root and the development version under dev/.
To keep an older release on the site, add it to VERSIONS and build its tag into its folder
in the workflow.
"""
import json
import sys

SITE = "https://duc-nguyen1410.github.io/LattiFlow"
VERSIONS = [   # name in the menu, key, folder under the site root
    ("stable (released)", "stable", ""),
    ("dev (unreleased)", "dev", "dev/"),
    ("0.5.0", "0.5.0", "0.5.0/"),
    ("0.4.0", "0.4.0", "0.4.0/"),
    ("0.3.2", "0.3.2", "0.3.2/"),
    ("0.3.1", "0.3.1", "0.3.1/"),
    ("0.3.0", "0.3.0", "0.3.0/"),
    ("0.2.0", "0.2.0", "0.2.0/"),
]
LINE = {
    "stable": f"Documentation of the released version. The development version is <a href='{SITE}/dev/'>here</a>.",
    "dev": f"Documentation of the development version (unreleased). The released version is <a href='{SITE}/'>here</a>.",
    "0.5.0": f"Documentation of version 0.5.0. The newest released version is <a href='{SITE}/'>here</a>.",
    "0.4.0": f"Documentation of version 0.4.0. The newest released version is <a href='{SITE}/'>here</a>.",
    "0.3.2": f"Documentation of version 0.3.2. The newest released version is <a href='{SITE}/'>here</a>.",
    "0.3.1": f"Documentation of version 0.3.1. The newest released version is <a href='{SITE}/'>here</a>.",
    "0.3.0": f"Documentation of version 0.3.0. The newest released version is <a href='{SITE}/'>here</a>.",
    "0.2.0": f"Documentation of version 0.2.0. The newest released version is <a href='{SITE}/'>here</a>.",
}

if sys.argv[1] == "--json":
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump([{"name": n, "version": k, "url": f"{SITE}/{d}"} for n, k, d in VERSIONS], f, indent=1)
else:
    conf, key = sys.argv[1], sys.argv[2]
    with open(conf, "a", encoding="utf-8") as f:
        f.write(f'''

# added by .github/version_menu.py for the published site
html_theme_options["switcher"] = {{"json_url": "{SITE}/versions.json", "version_match": "{key}"}}
html_theme_options["check_switcher"] = False
html_theme_options["navbar_end"] = ["version-switcher", "theme-switcher", "navbar-icon-links"]
html_theme_options["announcement"] = "{LINE[key]}"
''')
