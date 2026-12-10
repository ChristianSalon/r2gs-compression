import argparse

import napari
import numpy as np


def main() -> None:
    # Parse arguments
    parser = argparse.ArgumentParser(description="3D Volume and XYZ slice viewer")
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to .npy volume")
    args = parser.parse_args()

    volume = np.load(args.input)
    viewer = napari.Viewer()

    axes = [
        (f"XY", volume),
        (f"XZ", np.swapaxes(volume, 0, 1)),
        (f"YZ", np.swapaxes(volume, 0, 2)),
    ]
    for name, data in axes:
        viewer.add_image(data, name=name)

    viewer.grid.enabled = True
    viewer.grid.shape = (1, 3)

    napari.run()


if __name__ == "__main__":
    main()
