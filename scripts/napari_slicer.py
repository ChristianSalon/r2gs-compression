import argparse

import napari
import numpy as np


def main() -> None:
    # Parse arguments
    parser = argparse.ArgumentParser(description="Napari 3D Volume and XYZ slice viewer")
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to .npy volume")
    parser.add_argument("-sx", "--spacing-x", type=float, default=1.0, help="Volume X-axis spacing")
    parser.add_argument("-sy", "--spacing-y", type=float, default=1.0, help="Volume Y-axis spacing")
    parser.add_argument("-sz", "--spacing-z", type=float, default=1.0, help="Volume Z-axis spacing")
    args = parser.parse_args()

    sx, sy, sz = args.spacing_x, args.spacing_y, args.spacing_z

    volume = np.load(args.input)
    viewer = napari.Viewer()

    axes = [
        (f"XY", volume, (sz, sy, sx)),
        (f"XZ", np.swapaxes(volume, 0, 1), (sy, sz, sx)),
        (f"YZ", np.swapaxes(volume, 0, 2), (sx, sy, sz)),
    ]
    for name, data, scale in axes:
        viewer.add_image(data, name=name, scale=scale)

    viewer.grid.enabled = True
    viewer.grid.shape = (1, 3)

    napari.run()


if __name__ == "__main__":
    main()
