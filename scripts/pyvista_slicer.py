import argparse

import numpy as np
import pyvista as pv

WINDOW_SIZE = [1000, 800]


def load_volume(path):
    vol = np.load(path).astype(float)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {vol.shape}")

    return vol


def build_grid(volume, spacing=(1.0, 1.0, 1.0)):
    grid = pv.ImageData()

    grid.dimensions = np.array(volume.shape) + 1
    grid.spacing = spacing
    grid.origin = (0.0, 0.0, 0.0)
    grid.cell_data["values"] = volume.flatten(order="F")

    return grid.cell_data_to_point_data()


def main() -> None:
    # Parse arguments
    parser = argparse.ArgumentParser(description="Pyvista 3D Volume and XYZ slice viewer")
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to .npy volume")
    parser.add_argument("-sx", "--spacing-x", type=float, default=1.0, help="Volume X-axis spacing")
    parser.add_argument("-sy", "--spacing-y", type=float, default=1.0, help="Volume Y-axis spacing")
    parser.add_argument("-sz", "--spacing-z", type=float, default=1.0, help="Volume Z-axis spacing")
    args = parser.parse_args()

    sx, sy, sz = args.spacing_x, args.spacing_y, args.spacing_z

    volume = load_volume(args.input)
    nz, ny, nx = volume.shape

    volume_xyz = np.transpose(volume, (2, 1, 0))

    mesh = build_grid(volume_xyz, spacing=[sx, sy, sz])
    cx, cy, cz = mesh.center

    plotter = pv.Plotter(shape=(2, 2), window_size=WINDOW_SIZE)

    # Top left - 3D Volume
    half_size = volume.shape[0] // 2
    # Set half to zero to show the inner structure
    half_volume = volume.copy()
    half_volume[:half_size, :, :] = 0
    half_volume_xyz = np.transpose(half_volume, (2, 1, 0))
    half_mesh = build_grid(half_volume_xyz, spacing=[sx, sy, sz])

    plotter.subplot(0, 0)
    plotter.add_text("3D Volume", position="upper_left", font_size=10)
    plotter.add_volume(half_mesh, scalars="values")
    plotter.add_axes()

    # Helper to configure a slice subplot + slider from 0 to max_index
    def setup_slice_panel(row, col, title, axis_index, normal, max_index, step_size, slider_x0, slider_x1, slider_y):
        def coord_from_index(index):
            return (int(round(index)) + 0.5) * step_size

        def update_slice(value):
            plotter.subplot(row, col)

            index = int(round(value))
            origin = [cx, cy, cz]
            origin[axis_index] = coord_from_index(index)
            sliced = mesh.slice(normal=normal, origin=tuple(origin))
            plotter.add_mesh(sliced, scalars="values", name=actor_name, show_scalar_bar=False)

        plotter.subplot(row, col)
        plotter.add_text(title, position="upper_left", font_size=10)
        actor_name = f"slice_{axis_index}"

        # Face-on view of the selected plane
        if axis_index == 0:  # X
            view_vector = (1, 0, 0)
            view_up = (0, 0, 1)
        elif axis_index == 1:  # Y
            view_vector = (0, 1, 0)
            view_up = (0, 0, 1)
        else:  # Z
            view_vector = (0, 0, 1)
            view_up = (0, 1, 0)

        plotter.camera_position = [
            np.array(mesh.center) + np.array(view_vector) * 100,
            mesh.center,
            view_up,
        ]
        plotter.reset_camera()

        init_index = max_index // 2
        update_slice(init_index)

        plotter.add_slider_widget(
            callback=update_slice,
            rng=[0, max_index],
            value=init_index,
            pointa=(slider_x0, slider_y),
            pointb=(slider_x1, slider_y),
            fmt="%.0f",
        )

    # Top right
    setup_slice_panel(0, 1, "X Slice", 0, (1, 0, 0), nx - 1, sx, 0.1, 0.9, 0.05)
    # Bottom left
    setup_slice_panel(1, 0, "Y Slice", 1, (0, 1, 0), ny - 1, sy, 0.1, 0.9, 0.05)
    # Bottom right
    setup_slice_panel(1, 1, "Z Slice", 2, (0, 0, 1), nz - 1, sz, 0.1, 0.9, 0.05)

    plotter.show(title="3D Volume and XYZ Slice Viewer")


if __name__ == "__main__":
    main()
