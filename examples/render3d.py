"""Off-screen volume rendering of 3D Lattiflow fields with VTK.

The whole field is drawn as a semi-transparent volume: values near the middle
of the range are transparent, values towards either end become coloured and
opaque (blue for low, orange or red for high), so plumes and fingers show as
glowing columns. Used by examples/convection3d.py; also re-renders saved
frames without rerunning the simulation:

    python examples/render3d.py build/media/fingers3d   # field_*.npy -> frame_*.png

Needs the `vtk` Python package (in the LattiFlow conda env).
"""
import json
import pathlib
import sys

import numpy as np
import vtk
from vtk.util import numpy_support

# colour of the low and high ends of the field (r, g, b)
PRESETS = {
    "fingers": ((0.10, 0.45, 0.85), (1.00, 0.55, 0.05)),  # fresh blue, salty orange
    "rbc": ((0.15, 0.35, 0.85), (0.90, 0.15, 0.10)),      # cold blue, hot red
}


def to_uint8(c):
    """Field in [0, 1] -> uint8 (what is saved per frame and rendered)."""
    return np.clip(np.rint(np.asarray(c) * 255), 0, 255).astype(np.uint8)


# (clear, peak) per preset: RBC fades the hot/cold wall layers to show the plumes
TUNE = {"fingers": (0.08, 0.3), "rbc": (0.06, 0.25)}


def render_volume(path, field, preset, size=(480, 300), clear=None, opacity=0.5, peak=None,
                  elevation=18, azimuth=-30, zoom=1.35):
    """Write one PNG of the uint8 field (nx, ny, nz), z up.

    clear   : half-width of the transparent band around the middle (0.5)
    opacity : largest opacity per unit length
    peak    : None -> opacity grows up to the ends of the range; a number ->
              opacity is largest at 0.5 +- peak and fades towards the ends
              (hides thin wall layers at the end values, e.g. in convection)
    """
    low, high = PRESETS[preset]
    if clear is None:
        clear, peak = TUNE[preset]
    img = vtk.vtkImageData()
    img.SetDimensions(*field.shape)
    arr = numpy_support.numpy_to_vtk(field.ravel(order="F"), deep=True,
                                     array_type=vtk.VTK_UNSIGNED_CHAR)
    img.GetPointData().SetScalars(arr)

    color = vtk.vtkColorTransferFunction()
    color.AddRGBPoint(0, *low)
    color.AddRGBPoint(255 * (0.5 - clear), *low)
    color.AddRGBPoint(127.5, 1, 1, 1)
    color.AddRGBPoint(255 * (0.5 + clear), *high)
    color.AddRGBPoint(255, *high)
    alpha = vtk.vtkPiecewiseFunction()
    end = opacity if peak is None else 0.1 * opacity
    alpha.AddPoint(0, end)
    if peak is not None:
        alpha.AddPoint(255 * (0.5 - peak), opacity)
    alpha.AddPoint(255 * (0.5 - clear), 0.0)
    alpha.AddPoint(255 * (0.5 + clear), 0.0)
    if peak is not None:
        alpha.AddPoint(255 * (0.5 + peak), opacity)
    alpha.AddPoint(255, end)
    prop = vtk.vtkVolumeProperty()
    prop.SetColor(color)
    prop.SetScalarOpacity(alpha)
    prop.SetScalarOpacityUnitDistance(4.0)
    prop.SetInterpolationTypeToLinear()
    prop.ShadeOn()
    prop.SetAmbient(0.4)
    prop.SetDiffuse(0.7)
    prop.SetSpecular(0.2)

    mapper = vtk.vtkSmartVolumeMapper()
    mapper.SetInputData(img)
    volume = vtk.vtkVolume()
    volume.SetMapper(mapper)
    volume.SetProperty(prop)

    ren = vtk.vtkRenderer()
    ren.SetBackground(1, 1, 1)
    ren.AddVolume(volume)
    outline = vtk.vtkOutlineFilter()
    outline.SetInputData(img)
    om = vtk.vtkPolyDataMapper()
    om.SetInputConnection(outline.GetOutputPort())
    oa = vtk.vtkActor()
    oa.SetMapper(om)
    oa.GetProperty().SetColor(0.4, 0.4, 0.4)
    ren.AddActor(oa)

    cam = ren.GetActiveCamera()  # side view, slightly from above (z up)
    nx, ny, nz = field.shape
    cam.SetFocalPoint(nx / 2, ny / 2, nz / 2)
    cam.SetPosition(nx / 2, -3 * ny, nz / 2)
    cam.SetViewUp(0, 0, 1)
    cam.Azimuth(azimuth)
    cam.Elevation(elevation)
    cam.OrthogonalizeViewUp()
    ren.ResetCamera()
    cam.Zoom(zoom)

    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1)
    win.AddRenderer(ren)
    win.SetSize(*size)
    win.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(win)
    grab.ReadFrontBufferOff()
    grab.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(path))
    writer.SetInputConnection(grab.GetOutputPort())
    writer.Write()
    win.Finalize()


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    preset = json.loads((folder / "meta.json").read_text())["preset"]
    fields = sorted(folder.glob("field_*.npy"))
    for k, f in enumerate(fields):
        render_volume(folder / f.name.replace("field_", "frame_").replace(".npy", ".png"),
                      np.load(f), preset)
        print(f"frame {k + 1}/{len(fields)}", end="\r")
    print()
