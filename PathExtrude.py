import gmsh
import numpy as np
import numpy.typing as npt


def createLines(PointTags):
    """
    Creates line objects in Gmsh between the given point tags.

    :param PointTags: An array of point tags to connect with lines. Must be ordered.
    :return: An array of line tags created in Gmsh.
    """

    LineTags = np.empty((0, 1), dtype=int)
    NPoints = len(PointTags)
    for i in range(1, NPoints):
        LineTags = np.append(
            LineTags, [gmsh.model.occ.addLine(PointTags[i-1], PointTags[i])])

    LineTags = np.append(
        LineTags, [gmsh.model.occ.addLine(PointTags[-1], PointTags[0])])

    return LineTags


def setMeshingOptions(Width, Depth, Height, lc=4):
    """
    Sets meshing options in Gmsh to create a mesh with the specified characteristic length and dimensions.

    :param Width: The width of the bounding box for meshing.
    :param Depth: The depth of the bounding box for meshing.
    :param Height: The height of the bounding box for meshing.
    :param lc: The characteristic length for meshing (default is 4).
    """

    gmsh.model.mesh.field.add("Box", 6)
    gmsh.model.mesh.field.setNumber(6, "VIn", lc)
    gmsh.model.mesh.field.setNumber(6, "VOut", lc)
    gmsh.model.mesh.field.setNumber(6, "XMin", 0)
    gmsh.model.mesh.field.setNumber(6, "XMax", Width)
    gmsh.model.mesh.field.setNumber(6, "YMin", 0)
    gmsh.model.mesh.field.setNumber(6, "YMax", Depth)
    gmsh.model.mesh.field.setNumber(6, "ZMin", 0)
    gmsh.model.mesh.field.setNumber(6, "ZMax", Height)
    gmsh.model.mesh.field.setNumber(6, "Thickness", 3)

    gmsh.model.mesh.field.setAsBackgroundMesh(6)

    gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)


def findCenter(path: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Utility method to find the center of a path defined by an array of (x, y) coordinates.

    :param path: An array of shape (N, 2) containing the (x, y) coordinates of the path.
    :return: An array containing the (x, y) coordinates of the center of the path.
    """
    XAverage = np.mean(path[:, 0])
    YAverage = np.mean(path[:, 1])

    return np.array([XAverage, YAverage], dtype=np.float64)


def createGeometry(path: npt.NDArray[np.float64], extrude_height: float, lc=1):
    """
    Creates the outer geometry of a path by extruding a surface defined by the path.

    :param path: An array of shape (N, 2) containing the (x, y) coordinates of the path.
    :param extrude_height: The height to extrude the surface.
    :param lc: The characteristic length for meshing (default is 1).

    :return: An array of dimension tags for the resulting geometry.
    """
    PointTags = np.empty((0, 1), int)

    for (XValue, YValue) in path:
        PointTags = np.append(
            PointTags, [gmsh.model.occ.addPoint(XValue, YValue, 0, lc)])

    LineTags = createLines(PointTags)
    WireLoop = gmsh.model.occ.addWire(LineTags)
    SurfaceTag = gmsh.model.occ.addPlaneSurface([WireLoop])

    ExtrudeDimTags = gmsh.model.occ.extrude(
        [(2, SurfaceTag)], 0, 0, extrude_height)

    HalfDimTag = ExtrudeDimTags[1]

    HalfCopyDimTag = gmsh.model.occ.copy([HalfDimTag])
    gmsh.model.occ.affineTransform(
        HalfCopyDimTag, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0])

    FusionOut = gmsh.model.occ.fuse([HalfDimTag], HalfCopyDimTag)
    ResultDimTags = FusionOut[0]

    gmsh.model.occ.remove([(1, t) for t in LineTags], recursive=True)

    return ResultDimTags


def createCavity(path: npt.NDArray[np.float64], extrude_height: float, curve_offset: float, lc=1):
    """
    Creates the inner cavity of a path by extruding a surface defined by a shrunk version of the path.

    :param path: An array of shape (N, 2) containing the (x, y) coordinates of the path.
    :param extrude_height: The height to extrude the surface.
    :param curve_offset: The distance to offset the curve inward to create the cavity.
    This value depends on the magnitude of the path coordinates.
    :param lc: The characteristic length for meshing (default is 1).

    :return: An array of dimension tags for the resulting cavity geometry.
    """
    PointTags = np.empty((0, 1), int)

    for (XValue, YValue) in path:
        PointTags = np.append(
            PointTags, [gmsh.model.occ.addPoint(XValue, YValue, 0, lc)])

    LineTags = createLines(PointTags)

    WireLoop = gmsh.model.occ.addWire(LineTags)

    OffsetEntities = gmsh.model.occ.offsetCurve(WireLoop, curve_offset)

    InnerCurveTags = [tag for dim, tag in OffsetEntities]
    InnerLoop = gmsh.model.occ.addCurveLoop(InnerCurveTags)

    SurfaceTag = gmsh.model.occ.addPlaneSurface([InnerLoop])

    ExtrudeDimTags = gmsh.model.occ.extrude(
        [(2, SurfaceTag)], 0, 0, extrude_height)

    HalfDimTag = ExtrudeDimTags[1]

    HalfCopyDimTag = gmsh.model.occ.copy([HalfDimTag])
    gmsh.model.occ.affineTransform(
        HalfCopyDimTag, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0])

    FusionOut = gmsh.model.occ.fuse([HalfDimTag], HalfCopyDimTag)
    ResultDimTags = FusionOut[0]

    gmsh.model.occ.remove([(1, t) for t in LineTags], recursive=True)

    return ResultDimTags


def main():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)

    gmsh.model.add("PathExtrude")
    gmsh.logger.start()

    with open('path.txt', 'r') as f:
        path = eval(f.read())
        # remove duplicates but maintain order
        path = list(dict.fromkeys(path))
        path = np.array(path, dtype=np.float64)

    Width = np.max(path[:, 0]) - np.min(path[:, 0])
    Depth = np.max(path[:, 1]) - np.min(path[:, 1])
    Height = 30

    MainBodyTags = createGeometry(path, Height)

    gmsh.model.occ.synchronize()
    gmsh.write('PathExtrude_Parametric.step')

    setMeshingOptions(Width, Depth, Height, 3.5)

    gmsh.model.mesh.generate(2)
    gmsh.write('PathExtrude_Surface.stl')

    gmsh.model.mesh.generate(3)
    gmsh.model.occ.synchronize()
    gmsh.write('PathExtrude_Volumetric.vtk')

    gmsh.clear()

    CavityTags = createCavity(path, Height, -50)

    gmsh.model.mesh.generate(2)
    gmsh.model.occ.synchronize()
    gmsh.write('PathExtrude_Cavity.stl')

    # gmsh.model.occ.synchronize()
    # gmsh.fltk.run()


if __name__ == "__main__":
    main()
