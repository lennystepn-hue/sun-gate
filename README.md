# sun gate

**A 45 second drone flight that nobody ever flew.** Out of a lake, through a forest, through a hole in a mountain, over a sea of clouds, into the ocean. No camera, no drone, no footage, no image or video model. Every picture is computed from the code in this repository.

<p align="center">
  <img src="docs/preview.webp" width="400" alt="Moving preview: out of the water, through the forest, through the rock arch, over the clouds and into the sea">
</p>

<p align="center"><a href="https://github.com/lennystepn-hue/sun-gate/releases/latest"><b>Watch the full film with sound</b></a></p>

| | | | |
|---|---|---|---|
| ![Light under water](docs/1-deep.jpg) | ![Half in the water](docs/2-surface.jpg) | ![The lake](docs/3-lake.jpg) | ![The forest](docs/4-forest.jpg) |
| ![The gate](docs/5-gate.jpg) | ![The clouds](docs/6-clouds.jpg) | ![The sea](docs/7-sea.jpg) | ![The dive](docs/8-dive.jpg) |

Written by Claude Opus 5.6 in Claude Code, directed by [Lenny Enderle](https://github.com/lennystepn-hue).

## How it works

| File | What it does |
|---|---|
| `src/terrain.py`, `main1.py`, `main2.py` | Rock rises and rain cuts it down for a few hundred thousand years, first on an 8 m grid, then at 2 m with layers, gullies, rubble and snow. |
| `src/rock.py` | The cliffs and the arch as distance fields, so there can be overhangs, a tunnel and broken edges. Turned into a mesh with marching cubes. |
| `src/path.py`, `ends.py` | The flight, picture by picture: position, view, lean. `ends.py` flies both water crossings. |
| `src/fog.py` | Mist, clouds and air. Walks along every line of sight in PyTorch and keeps what it gathers in 48 layers of depth. |
| `src/scene.py` | The world in Blender Cycles: 75,255 trees, bushes, stones, water, 84 birds, sun and sky. |
| `src/near.py` | The skin of the water, shared by Blender and the underwater renderer, so that both meet at the same line. |
| `src/cross.py` | Everything with water on the glass: light under the waves, about 440,000 single bubbles, the water line on the lens, the film of water that runs off. |
| `src/cam.py`, `air.py`, `reel.py` | The camera: glare, exposure that follows the light, colour, and the finished film. |
| `audio/` | Voice, sounds and score come from ElevenLabs. `mix.py` places them along the flown path, and gives every bubble its own pitch (3.26 divided by its radius in metres). |

## Render it yourself

You need an NVIDIA card with about 24 GB on Linux, or an account at [modal.com](https://modal.com). Blender 5.3, Python 3.12.

**In the cloud.** This costs money: about 10 dollars for the whole film at full quality.

```bash
pip install modal && modal setup
python -m modal run cloud/app.py::world
python -m modal run cloud/app.py::film
python -m modal volume get sun-gate film.mp4
```

**On your own machine:**

```bash
pip install -r requirements.txt
for s in main1 main2 path rock far ends; do python src/$s.py; done
blender -b --factory-startup -P src/sky.py
blender -b --factory-startup -P src/scene.py -- 41-1042 64 100 above
python src/cross.py 0-125,1028-1079 glass above
python src/reel.py glass+above 0 1079
```

(We only ever rendered this film in the cloud, so the list above is the same order of steps, but not tested on a single machine.)

All results land in `out/` (change it with `OUT=...`). Finished pictures of `scene.py` are skipped, so you can stop and go on. For a quick look, give it a few pictures and fewer samples: `-- 60,528 16 50 test`, then `python src/peek.py test 60,528 look`.

**Sound**, if you want it (needs `ELEVENLABS_API_KEY`, costs a little):

```bash
python audio/make.py vo && python audio/make.py sfx && python audio/make.py music stimme
python audio/mix.py
python audio/join.py out/film.mp4 sun-gate.mp4
```

## Good to know

- The film was rendered in several passes while the code was still changing. A fresh render gives the same flight and the same mountain, but single bushes, stones and bubbles fall differently.
- The code was written fast, for one film. The lines were short on names and long on maths, then laid out by a formatter. It is meant to be read, taken apart and reused, not installed as a library.
- `audio/mix.py` picks single takes of the voice by name. New recordings will sound different, so you may have to choose again.

## License

The code is under the [MIT license](LICENSE). The film, the pictures and the sound are © 2026 Lenny Enderle: share them if you like, with credit.
