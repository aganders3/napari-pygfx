# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "napari[pyqt6] @ git+https://github.com/napari/napari",
#     "napari-pygfx @ git+https://github.com/aganders3/napari-pygfx",
#     "scikit-image",
# ]
# ///
"""Run napari's "everything" example on the experimental pygfx backend.

    uv run run_everything.py            # pygfx backend
    uv run run_everything.py --vispy    # same scene on vispy, to compare

The example is fetched from napari's main branch (it isn't shipped in the
wheel), so this needs network access on first run.
"""

import runpy
import sys
import tempfile
import urllib.request
from pathlib import Path

EXAMPLE_URL = 'https://raw.githubusercontent.com/napari/napari/main/examples/everything.py'


def main() -> None:
    if '--vispy' not in sys.argv:
        import napari_pygfx

        napari_pygfx.install()
        print('napari-pygfx backend installed')
    else:
        print('using the vispy backend')

    path = Path(tempfile.gettempdir()) / 'napari_everything.py'
    if not path.exists():
        urllib.request.urlretrieve(EXAMPLE_URL, path)
    runpy.run_path(str(path), run_name='__main__')


if __name__ == '__main__':
    main()
