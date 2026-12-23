from pathlib import Path
import os
_CODE = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('INSOMNIA_DATA', _CODE.parent / 'Data')).expanduser().resolve()
_OUT = Path(os.environ.get('INSOMNIA_OUTPUT', _CODE / 'rendered')).expanduser().resolve()

from PIL import Image
import matplotlib as mpl
import matplotlib.pyplot as plt

# Absolute panel paths: this composite can be rebuilt from any working directory.
PANEL_FILES = {k: _OUT / f for k,f in {'A': 'S5a.png', 'B': 'S5b.png', 'C': 'S5c.png'}.items()}
OUTPUT_STEM = _OUT / 'S5'
CONFIG = {'name': 'Supplementary_Figure_5', 'size': [7.2, 2.85], 'archetype': 'quantitative grid', 'positions': {'A': [0.03, 0.08, 0.29, 0.84], 'B': [0.355, 0.08, 0.29, 0.84], 'C': [0.6799999999999999, 0.08, 0.29, 0.84]}}

mpl.rcParams.update({
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "svg.fonttype": "none", "pdf.fonttype": 42,
})


def main():
    if not OUTPUT_STEM.is_absolute():
        raise AssertionError(OUTPUT_STEM)
    fig = plt.figure(figsize=CONFIG["size"], facecolor="white")
    for letter, position in CONFIG["positions"].items():
        path = PANEL_FILES[letter]
        if not path.is_absolute():
            raise AssertionError(path)
        if not path.exists():
            raise FileNotFoundError(path)
        ax = fig.add_axes(position)
        ax.imshow(Image.open(path).convert("RGB"))
        ax.set_axis_off()
    OUTPUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=int(os.environ.get("INSOMNIA_DPI", "300")), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        OUTPUT_STEM.with_suffix(".tiff"), dpi=int(os.environ.get("INSOMNIA_DPI", "300")), bbox_inches="tight", pad_inches=0.02,
        pil_kwargs={"compression": "tiff_lzw"}
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
