import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

AXIS_MAP = {"x": 0, "y": 1, "z": 2}


def load_volume(path: str) -> NDArray[np.float64]:
    vol = np.load(path).astype(np.float64)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {vol.shape}")

    return vol


def extract_slice(volume: NDArray[np.float64], axis: str, index: int) -> NDArray[np.float64]:
    axis_index = AXIS_MAP[axis]
    size = volume.shape[axis_index]
    if index < 0 or index >= size:
        raise IndexError(f"Index {index} out of range [0, {size - 1}] for axis '{axis}'")

    if axis_index == 0:
        return volume[index, :, :]
    if axis_index == 1:
        return volume[:, index, :]
    return volume[:, :, index]


def save_slice_image(slice_2d: NDArray[np.float64], out_path: Path, min_value: float, max_value: float) -> None:
    # Normalize volume values to [0, 1]
    if max_value > min_value:
        norm = np.clip((slice_2d - min_value) / (max_value - min_value), 0.0, 1.0)
    else:
        norm = np.zeros_like(slice_2d, dtype=np.float64)

    # Convert values to RGB
    # (height, width)
    gray = np.round(norm * 255.0).astype(np.uint8)
    # (height, width, 3)
    rgb = np.stack([gray, gray, gray], axis=-1)
    rgb = np.flipud(rgb)

    img = pv.ImageData(dimensions=(rgb.shape[1], rgb.shape[0], 1))
    # (N, 3)
    img.point_data["rgb"] = rgb.reshape(-1, 3, order="C")
    img.set_active_scalars("rgb")

    # Save slice
    plotter = pv.Plotter(off_screen=True, window_size=[rgb.shape[1], rgb.shape[0]])
    plotter.enable_parallel_projection()
    plotter.add_mesh(img, rgb=True)
    plotter.view_xy()
    plotter.camera.tight()
    plotter.screenshot(str(out_path))
    plotter.close()


def main() -> None:
    # Parse arguments
    parser = argparse.ArgumentParser(description="Export slice images from 3D volume")
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to .npy volume")
    parser.add_argument("-o", "--output", type=str, required=True, help="Output directory")
    parser.add_argument(
        "-a",
        "--axis",
        type=str,
        nargs="+",
        choices=["x", "y", "z"],
        default=["x", "y", "z"],
        help="Exported slice axis",
    )
    parser.add_argument("-v", "--values", type=int, required=True, nargs="+", help="Slice indices")
    args = parser.parse_args()

    volume = load_volume(args.input)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Get volume min and max values
    min_value = float(np.nanmin(volume))
    max_value = float(np.nanmax(volume))

    # Export slices
    for axis in args.axis:
        for index in args.values:
            slice_2d = extract_slice(volume, axis, index)

            out_file = out_dir / f"slice_{axis}_{index}.png"
            save_slice_image(slice_2d, out_file, min_value=min_value, max_value=max_value)


if __name__ == "__main__":
    main()
