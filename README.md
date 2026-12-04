# Eldflugan

A parametric 3D CAD reconstruction of **Eldflugan**, a model aircraft published as full-size plans in the Swedish magazine
*Modellflyg Nytt* (issues 3/88, 4/88 and 5/88). The model is written in Python with
[build123d](https://github.com/gumyr/build123d) and exports every part as a STEP file, plus a full assembly.

![Assembly preview](step/preview.png)

Span 1200 mm · wing chord 199 mm · fuselage 770 mm + 10 mm nose piece · stab span 435 mm.

## Repository layout

| Path | Contents |
|---|---|
| `cad/eldflugan.py` | The parametric model. All dimensions in mm, read from the 1:1 magazine plans. |
| `step/eldflugan_assembly.step` | Every part placed in position, grouped as fuselage / landing_gear / wing / fin / stabiliser. |
| `step/parts/<group>/<part>.step` | One file per unique part, flat in its own frame (sheet parts lie in XY, thickness along +Z). |
| `step/parts_list.csv` | Bill of materials: quantity, material, size and source note for each part. |
| `step/README.md` | Scale check against the plans, modelling assumptions and what is not modelled. |

## Regenerating the STEP files

Requires Python 3.12 or later. Dependencies are pinned in `pyproject.toml`.

```sh
pip install .
python cad/eldflugan.py
```

This rewrites everything under `step/` except `preview.png`, which is not produced by the script.

## Using the parts

- Quantities are in `parts_list.csv`. Left-hand parts are mirror images of the exported file.
- Assembly frame: X points aft (0 at the front of the fuselage sides), Y to starboard, Z up (0 at the underside of the cabin).
- Expect ±1–3 mm over long parts, from stitching the scanned plan pages together.
  See [`step/README.md`](step/README.md) for the full list of assumptions before cutting anything.

## Source

The geometry comes from the plans in *Modellflyg Nytt* 3/88 (fuselage and fin), 4/88 (wing and stabiliser) and
5/88 (flaps, slots and floats, sketches only). The magazine scans are not included in this repository.

## License

The code and the generated files in this repository are released under the [MIT No Attribution](LICENSE) licence.
It covers this reconstruction only, not the original Eldflugan design or the published plans.
