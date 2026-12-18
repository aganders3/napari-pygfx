# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "napari[pyqt6] @ git+https://github.com/aganders3/napari@rendering-backend-setting",
#     "napari-pygfx @ git+https://github.com/aganders3/napari-pygfx@use-napari-seams",
#     "scikit-image",
# ]
#
# [tool.uv]
# # the fork has no recent tags, so napari reports an old version; ignore
# # napari-pygfx's napari>=0.7 and take the branch as is
# override-dependencies = [
#     "napari[pyqt6] @ git+https://github.com/aganders3/napari@rendering-backend-setting",
# ]
# ///
"""Run napari's "everything" example on the experimental pygfx backend.

    uv run run_everything.py                 # pygfx backend
    uv run run_everything.py --vispy         # same scene on vispy, to compare
    uv run run_everything.py --side-by-side  # vispy, plus a pygfx view beside it

napari comes from the branch with the backend seams
(``experimental.rendering_backend``). With a napari without them, this falls
back to ``napari_pygfx.install()``.

The example is fetched from napari's main branch (it isn't shipped in the
wheel), so this needs network access on first run.
"""

import os
import runpy
import sys
import tempfile
import urllib.request
from pathlib import Path

EXAMPLE_URL = 'https://raw.githubusercontent.com/napari/napari/main/examples/everything.py'


def _has_backend_setting() -> bool:
    from napari.settings._experimental import ExperimentalSettings

    return 'rendering_backend' in ExperimentalSettings.model_fields


def main() -> None:
    vispy = '--vispy' in sys.argv
    side_by_side = '--side-by-side' in sys.argv
    if vispy or side_by_side:
        print('using the vispy backend' + (' with a pygfx view' if side_by_side else ''))
    elif _has_backend_setting():
        # read when napari first loads its settings; not saved to the settings file
        os.environ['NAPARI_EXPERIMENTAL_RENDERING_BACKEND'] = 'pygfx'
        print('using the pygfx backend (experimental.rendering_backend)')
    else:
        import napari_pygfx

        napari_pygfx.install()
        print('using the pygfx backend (napari_pygfx.install)')

    path = Path(tempfile.gettempdir()) / 'napari_everything.py'
    if not path.exists():
        urllib.request.urlretrieve(EXAMPLE_URL, path)
    # not '__main__', so the example doesn't call napari.run() itself
    runpy.run_path(str(path), run_name='napari_everything')

    import napari

    if side_by_side:
        import napari_pygfx

        napari_pygfx.add_pygfx_view(napari.current_viewer())
    napari.run()


if __name__ == '__main__':
    main()
