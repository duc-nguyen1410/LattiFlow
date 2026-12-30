"""The object that :meth:`lattiflow.Simulation.add_particles` returns."""

from __future__ import annotations

import numpy as _np

__all__ = ["Particles"]


class Particles:
    """Particles that follow the flow; made by :meth:`lattiflow.Simulation.add_particles`: those with
    the number ``id`` in the solver of ``sim``; ``diameter`` (m) and ``density`` (kg/m³) as given there."""

    def __init__(self, sim, id: int, diameter: float | None = None, density: float | None = None):
        self._sim, self._id, self._grain = sim, id, (diameter, density)

    def __repr__(self) -> str:
        text = f"{len(self.positions())} particles that follow the flow"
        d, rho = self._grain
        return text if d is None else f"{text}, diameter {d:g} m, density {rho:g} kg/m³, {rho / self._sim.units.rho0:g} times that of the fluid"

    def positions(self) -> _np.ndarray:
        """The positions now (m), shape ``(n, dim)``, in the order of ``start``.

        Crossings of periodic sides count: a particle that goes through the side
        at ``x = L`` goes on at ``x > L``, so the way it has gone is
        ``positions() - start``. Its place inside the domain is
        ``lower + (positions() - lower) % size``."""
        x = self._sim.solver.particle_positions(self._id)
        return _np.stack(self._sim._in_metres(x.T), axis=1)

    def write_vtk(self, path) -> str:
        """Write the positions now (m) to the file ``path`` for ParaView, a
        ``.vtp`` file of points; returns the path. A series in time::

            run.add_callback(lambda r: dye.write_vtk(f"out/dye_{r.step:08d}.vtp"), runner.EverySteps(100))
        """
        x = self.positions()
        n = len(x)
        points = _np.zeros((n, 3), dtype="<f8")
        points[:, : x.shape[1]] = x
        parts = [points, _np.arange(n, dtype="<i8"), _np.arange(1, n + 1, dtype="<i8")]
        at = [0, points.nbytes + 8, points.nbytes + 8 + parts[1].nbytes + 8]
        head = f"""<?xml version="1.0"?>
<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian" header_type="UInt64">
<PolyData>
<FieldData><DataArray type="Float64" Name="TimeValue" NumberOfTuples="1" format="ascii">{self._sim.time!r}</DataArray></FieldData>
<Piece NumberOfPoints="{n}" NumberOfVerts="{n}" NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="0">
<Points><DataArray type="Float64" Name="Points" NumberOfComponents="3" format="appended" offset="{at[0]}"/></Points>
<Verts><DataArray type="Int64" Name="connectivity" format="appended" offset="{at[1]}"/>
<DataArray type="Int64" Name="offsets" format="appended" offset="{at[2]}"/></Verts>
</Piece>
</PolyData>
<AppendedData encoding="raw">
_"""
        with open(path, "wb") as f:
            f.write(head.encode())
            for a in parts:
                f.write(_np.uint64(a.nbytes).astype("<u8").tobytes() + a.tobytes())
            f.write(b"\n</AppendedData>\n</VTKFile>\n")
        return str(path)
