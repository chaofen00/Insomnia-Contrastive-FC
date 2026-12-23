from pathlib import Path
import os
_CODE = Path(__file__).resolve().parents[2]
_DATA = Path(os.environ.get('INSOMNIA_DATA', _CODE.parent / 'Data')).expanduser().resolve()
_OUT = Path(os.environ.get('INSOMNIA_OUTPUT', _CODE / 'rendered')).expanduser().resolve()

from PIL import Image
import matplotlib as mpl
import matplotlib.pyplot as plt

# Absolute panel paths: this composite can be rebuilt from any working directory.
PANEL_FILES = {k: _OUT / f for k,f in {'A': 'F4a.png', 'B': 'F4b.png', 'C': 'F4c.png', 'D': 'F4d.png', 'E': 'F4e.png', 'F': 'F4f.png'}.items()}
OUTPUT_STEM = _OUT / 'F4'
CONFIG = {'name': 'Figure_4', 'size': [7.2, 5.55], 'archetype': 'schematic-led composite', 'positions': {'A': [0.03, 0.87, 0.94, 0.1], 'B': [0.03, 0.47, 0.29, 0.34], 'C': [0.35, 0.47, 0.36, 0.34], 'F': [0.75, 0.47, 0.22, 0.34], 'D': [0.07, 0.06, 0.4, 0.33], 'E': [0.54, 0.06, 0.4, 0.33]}}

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
