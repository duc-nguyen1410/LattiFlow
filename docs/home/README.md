# The home page

How the [home page](../index.md) is made and how to change it.

The texts stand in `docs/index.md`. The window with the steps and the two clips
with a slider are put together at every build of the site by `home_page.py`, a
small Sphinx extension, from the files of `docs/home/`:

| File | What it holds |
|---|---|
| `steps.toml` | tabs and steps of the window, in the order of the page, and the sentence below each clip |
| `steps.py` | reads `steps.toml`; leaves out what this version of LattiFlow cannot run |
| `scripts/<step>.py` | the script that a step prints |
| `equations/<step>.svg` | its equation, drawn by `equations.py` from the LaTeX source in `steps.toml` |
| `sliders/` | charts of the two clips with a slider, written by `sliders.py` |
| `first.py` | the first script, printed in the section Install |
| `../_static/home/` | style and script of the page, clips (`.mp4`) and still pictures (`.webp`) |

For another sentence, another order or a step less, change `steps.toml` and
[build the site](../README-site.md) again.

## Add a step, or change one

1. Write `docs/home/scripts/<step>.py`. The page prints it as it is. Its last
   line is `sim.run(time=...)`. Up to 16 lines of 51 characters fit, also on a
   phone. A flow that starts symmetric stays symmetric in double precision:
   `sim.add_noise(...)` gives it something to grow from.
2. Add the step to `steps.toml`. The entries are explained at the top of that
   file. The page leaves a step out as long as `Simulation` does not have all
   methods and parameters that its script uses; `python docs/home/steps.py`
   lists the steps and the reasons.
3. Draw the equation, see whether LattiFlow has a warning about the script, run
   it and make its clip:

   ```bash
   python docs/home/equations.py <step>
   python docs/home/clip.py --check <step>
   python docs/home/clip.py <step>
   ```

4. Build the site and check the page:

   ```bash
   sphinx-build -b html -W --keep-going docs build/site
   node docs/home/check_page.mjs build/site/index.html
   ```

`check_page.mjs` opens the page in a browser without a window. It looks at the
steps, the sliders, the links, the switch for light and dark, the keyboard,
eight widths from 320 to 1440 pixels, the contrast of every text in light and
dark, readers who ask for less motion, and the page without its script. With a
folder as second argument it also saves pictures of the page.

## Make the clips again

`clip.py` runs a script exactly as the page prints it and keeps pictures of the
run. From the folder of the repository, after `bash scripts/build.sh release`:

```bash
export PYTHONPATH=$PWD/build/release/python
python docs/home/clip.py                    # all steps, about an hour on a GPU
python docs/home/clip.py body --draw        # draw one again, without a new run
```

The two clips with a slider come from longer calculations:

```bash
python docs/home/sliders.py shape           # runs examples/adjoint_shape.py, about half an hour
python docs/ecs/cylinder_branches.py        # steady and periodic wakes, hours on a GPU
python docs/home/sliders.py wake            # draws them
```

| Tool | Needs, besides LattiFlow |
|---|---|
| `clip.py`, `sliders.py` | SciPy, Matplotlib, Pillow, ffmpeg |
| `equations.py` | LaTeX with `standalone`, `amsmath` and TikZ, and `dvisvgm` |
| `check_page.mjs` | Node.js 22 or newer, and Edge, Chrome or Chromium |
