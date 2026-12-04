"""Build an unstructured tetrahedral mesh of the MOBY phantom with gmsh.

The companion of ``generate_mesh_structured.py``.  That generator splits every
voxel into tetrahedra, so the mesh is uniform, enormous, and its interfaces are
staircases.  This one meshes the *geometry*: a graded unstructured mesh that
follows the body surface, resolves the lesion exactly, and refines towards the
vasculature while staying coarse in bulk tissue.

What "fitted to tissue labels" means here
-----------------------------------------
Two different things, because the structures are of two very different sizes.

**Conforming.**  The body surface, the outer tumour surface and the tumour-core
surface become actual mesh entities: three nested gmsh volumes (core inside
tumour inside body) sharing their interface triangles.  Cells in those volumes
are exactly inside the structure, so their labels are not a sampling of the
voxel grid but a geometric fact, and each region is face-connected by
construction.

**Sampled and repaired.**  The vasculature cannot be treated that way.  In this
phantom the arteries and veins are *one voxel* across (median inscribed radius
0.15 mm), so no tetrahedral mesh of a tractable size can conform to them.  They
are instead tagged by voxel lookup on a mesh that has been refined towards them,
and the result is then repaired so that it is face-connected -- see below.

Face-connectivity
-----------------
A thin structure sampled onto a mesh falls apart: neighbouring pieces touch at a
vertex or an edge but share no face, so they are disconnected for anything that
walks the mesh (DG transport, flow along a vessel, component analysis).  This is
not a meshing artefact alone -- the voxel data already has it.  Under face
(6-) connectivity the arteries break into 641 pieces and the veins into 769,
against 307 and 316 under corner (26-) connectivity.

So the generator takes the 26-connected components of each critical label as the
*structures that exist*, and guarantees that each one is a single face-connected
set of tetrahedra in the output.  It does not invent connections between
structures that are already separate in the data; merging those is a modelling
decision and is left alone.

The repair runs on the dual graph of the mesh.  For each split structure, one
multi-source Dijkstra from its own cells partitions the mesh into territories;
the cheapest link between two territories gives a candidate edge; a minimum
spanning tree over the fragments picks which links to realise; and the cells
along those paths are relabelled.  Edges are weighted by cell volume, so the
tree minimises the volume added rather than the number of cells.  Cells already
carrying another critical label are excluded from the paths, so a vein repair
never eats an artery.

Enclosed fragments
------------------
That exclusion means a fragment can be unreachable.  Once the element size
approaches the voxel size the two vessel trees are resolved finely enough to
touch, and a cell sampling a vein voxel can end up with artery cells on all four
of its faces -- a rasterisation artefact of the label grid, not anatomy.  At
--size-min 0.15 on the real phantom exactly one such cell appears, in the main
vein trunk.

It is dissolved into the tissue that encloses it, not bridged.  Bridging would
mean converting its artery neighbours to vein: that punches a hole in the artery
and wires the two trees together, and a false arterio-venous shunt is a far
worse modelling error for a perfusion model than the loss of one 0.0014 mm^3
cell.  The volume given up is reported per label, so a large one cannot pass
unnoticed -- if that number is ever more than a rounding error, the label data
and the element size want looking at, not the repair.

Usage
-----
    python generate_mesh_unstructured.py -f phantom_anatomy_0.h5 -o moby_mesh.xdmf

Serial only: the geometry, the tagging and the connectivity repair are all
global operations.  The mesh it writes is read in parallel by the rest of the
pipeline exactly like the structured one.
"""

import argparse
import os
import sys
import time

import gmsh
import h5py
import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import ufl
from mpi4py import MPI
from scipy.spatial import cKDTree
from skimage import measure

import basix.ufl
from dolfinx import mesh as dmesh
from dolfinx.io import XDMFFile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.environ.get("MOBYX_BASE_DIR", os.path.join(_HERE, "..")))
import mobyx  # noqa: E402

#: Labels that must come out face-connected.  Resolved to numbers through the
#: package's own tissue table rather than hard-coded.
CRITICAL = ("artery", "vein", "tumor", "tumor_core")

#: Label the structured generator writes onto the outermost shell of the body.
SKIN_LABEL = 2


class TooSmall(ValueError):
    """A structure that cannot carry an isosurface at this voxel size."""


# --------------------------------------------------------------------------
# voxel preparation
# --------------------------------------------------------------------------
def load_phantom(fname, z_bnds):
    """Read the phantom, crop in z, return ``(labels, spacing, origin)``."""
    with h5py.File(fname, "r") as fid:
        dset = fid["/phantom"]
        h = np.asarray(dset.attrs["spacing"], dtype=np.float64)
        labels = dset[:, :, z_bnds[0]:z_bnds[1]].astype(np.int32)
    origin = np.array([0.0, 0.0, z_bnds[0] * h[2]])
    return labels, h, origin


def add_skin(labels, iterations=1):
    """Relabel the outermost shell of the body as skin, as the legacy pipeline does."""
    body = labels > 0
    eroded = ndi.binary_erosion(body, iterations=iterations)
    labels = labels.copy()
    labels[np.logical_xor(body, eroded)] = SKIN_LABEL
    return labels


# --------------------------------------------------------------------------
# surfaces
# --------------------------------------------------------------------------
def taubin_smooth(verts, faces, n_iter=12, lam=0.5, mu=-0.53):
    """Taubin lambda/mu smoothing -- a Laplacian pass that does not shrink.

    Marching cubes on a voxel mask leaves staircase ripples that make the
    surface hard to parametrise.  A plain Laplacian smooths them but contracts
    the body; alternating a positive and a slightly larger negative step keeps
    the volume to first order.
    """
    n = len(verts)
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=n).astype(np.float64)
    deg[deg == 0] = 1.0
    verts = verts.copy()
    for i in range(2 * n_iter):
        acc = np.zeros_like(verts)
        np.add.at(acc, e[:, 0], verts[e[:, 1]])
        verts += (lam if i % 2 == 0 else mu) * (acc / deg[:, None] - verts)
    return verts


def largest_shell(verts, faces):
    """Keep only the largest connected component of a triangulation.

    Marching cubes does not bridge voxels that meet at a corner, so a region
    that is connected only diagonally comes out as several closed shells.  A
    surface loop must bound one shell, and gmsh's reaction to a loop holding
    several is to find the region and then declare it a void -- a silently
    empty volume rather than an error.  Trim here instead.

    Returns ``(verts, faces, n_components, dropped_fraction)``.
    """
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    g = sp.coo_matrix(
        (np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(verts),) * 2
    )
    n, comp = csgraph.connected_components(g, directed=False)
    if n == 1:
        return verts, faces, 1, 0.0

    counts = np.bincount(comp, minlength=n)
    keep = int(np.argmax(counts))
    fmask = comp[faces[:, 0]] == keep
    dropped = 1.0 - fmask.sum() / len(faces)

    vmask = comp == keep
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[vmask] = np.arange(int(vmask.sum()))
    return verts[vmask], remap[faces[fmask]], n, dropped


def enclosed_volume(verts, faces):
    """Volume enclosed by a closed oriented triangulation (divergence theorem)."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())) / 6.0


def extract_surface(mask, h, origin, downsample=1, sigma=0.8, smooth=12):
    """Closed triangulated surface of a voxel mask.

    The mask is padded with a layer of empty voxels first.  Without it a mask
    that reaches the edge of the array -- which the body does, because the z
    crop cuts through the mouse -- yields a surface with boundary edges, and an
    open surface bounds no volume: gmsh reports "no tetrahedra in region".
    Interior cavities are filled for the same reason; this phantom has two
    single-voxel ones that would otherwise become stray inner shells.
    """
    m = ndi.binary_fill_holes(mask)[::downsample, ::downsample, ::downsample]
    m = np.pad(m.astype(np.float32), 1)
    spacing = tuple(h * downsample)

    # A structure only a few voxels across is washed out by the pre-smoothing,
    # leaving nothing above the iso-level.  Back the smoothing off rather than
    # fail; if even the raw mask carries no isosurface it is too small to mesh.
    n_target = int(m.sum())
    if n_target == 0:
        raise TooSmall("empty mask")

    for s in (sigma, 0.5 * sigma, 0.0):
        field = ndi.gaussian_filter(m, s) if s > 0 else m
        # Smoothing erodes a small structure, so do not take the iso-level at
        # 0.5: take the level that encloses exactly as many voxels as the mask
        # had.  Without this a four-voxel core loses 90% of its volume.
        level = float(np.quantile(field, 1.0 - n_target / field.size))
        if field.min() < level < field.max():
            break
    else:
        raise TooSmall(f"{int(mask.sum())} voxels: no isosurface")

    verts, faces, _, _ = measure.marching_cubes(field, level, spacing=spacing)
    verts, faces, n_shell, dropped = largest_shell(verts, faces)
    # Taubin is volume-preserving only for a well-sampled surface; on a handful
    # of triangles it collapses, so scale the pass count with the surface.
    verts = taubin_smooth(verts, faces, min(smooth, len(verts) // 25))
    return verts + origin - np.asarray(spacing), faces, n_shell, dropped


def structure_shells(mask, h, origin, name, downsample, sigma, smooth,
                     min_voxels, log):
    """One closed surface per connected component of ``mask``.

    A surface loop must bound exactly one connected shell.  Handing gmsh a loop
    that holds several disjoint shells -- which is what happens if a structure's
    stray specks are extracted together with its body -- produces a volume it
    silently refuses to fill, so the components are separated here and each gets
    its own loop and its own volume.

    Components too small to carry a surface at this element size are dropped
    and reported; they fall back to voxel tagging like the vasculature.
    """
    # Face connectivity, not corner: the boundary of a 6-connected region is a
    # single closed surface, whereas a 26-connected one can fall into several.
    comps, n = ndi.label(mask, structure=ndi.generate_binary_structure(3, 1))
    sizes = np.bincount(comps.ravel(), minlength=n + 1)
    shells, dropped = [], 0
    for c in np.argsort(sizes[1:])[::-1] + 1:
        m = comps == c
        if sizes[c] < min_voxels:
            dropped += int(sizes[c])
            continue
        try:
            v, f, n_shell, frac = extract_surface(
                m, h, origin, downsample, sigma, smooth
            )
        except TooSmall:
            dropped += int(sizes[c])
            continue
        chi = len(v) - len(np.unique(np.sort(np.vstack(
            [f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)) + len(f)
        got, want = enclosed_volume(v, f), sizes[c] * h.prod()
        shells.append(dict(name=name, comp=int(c), verts=v, faces=f))
        note = "" if n_shell == 1 else \
            f"; trimmed {n_shell-1} detached shell(s), {100*frac:.2f}% of faces"
        log(f"  {name:10s} component {c}: {len(v):,} vertices, "
            f"{len(f):,} triangles, chi={chi}; encloses {got:.2f} mm^3 vs "
            f"{want:.2f} voxel ({100*(got/want - 1):+.1f}%){note}")
        if chi != 2:
            log(f"  {'':10s} WARNING: Euler characteristic {chi} != 2, the "
                f"shell is not a topological sphere")
    if dropped:
        log(f"  {name:10s} dropped {n - len(shells)} component(s), "
            f"{dropped} voxels ({dropped*h.prod():.3f} mm^3), below the "
            f"element size; they fall back to voxel tagging")
    return shells, comps


# --------------------------------------------------------------------------
# size field
# --------------------------------------------------------------------------
def build_size_field(labels, h, critical_labels, size_min, size_max, grading,
                     block):
    """Element size as a function of distance to the critical structures.

    ``size = clip(size_min + grading * distance, size_min, size_max)``.

    The field is reduced onto a coarser grid to keep the background file small,
    using a *minimum* over each block rather than subsampling: coarsening must
    never let gmsh believe elements may be larger than they are, or the
    refinement around a one-voxel vessel is simply missed.
    """
    crit = np.isin(labels, critical_labels)
    dist = ndi.distance_transform_edt(~crit, sampling=h)
    size = np.clip(size_min + grading * dist, size_min, size_max)

    if block > 1:
        pad = [(0, (-n) % block) for n in size.shape]
        padded = np.pad(size, pad, mode="edge")
        shape = (padded.shape[0] // block, block,
                 padded.shape[1] // block, block,
                 padded.shape[2] // block, block)
        size = padded.reshape(shape).min(axis=(1, 3, 5))
    return size.astype(np.float32), h * block


def write_background_field(path, origin, spacing, size):
    """gmsh ``Field.Structured`` text file: origin, spacing, counts, then values.

    Values run with the last index fastest, which is exactly C order for an
    ``(nx, ny, nz)`` array.
    """
    with open(path, "w") as fid:
        fid.write(f"{origin[0]} {origin[1]} {origin[2]}\n")
        fid.write(f"{spacing[0]} {spacing[1]} {spacing[2]}\n")
        fid.write(f"{size.shape[0]} {size.shape[1]} {size.shape[2]}\n")
        size.ravel(order="C").tofile(fid, sep="\n")
        fid.write("\n")


# --------------------------------------------------------------------------
# gmsh
# --------------------------------------------------------------------------
def build_mesh(shells, children, bg_file, size_min, size_max, classify_angle,
               verbose):
    """Mesh the nested volumes defined by ``shells``.

    ``shells[i]`` is a closed surface and ``children[i]`` lists the shells
    immediately inside it.  Volume *i* is then bounded on the outside by shell
    *i* and on the inside by its children, so every interface triangulation is
    shared by the two volumes it separates and the mesh is conforming across it.

    Returns ``(nodes, tets, region)`` with ``region[c]`` the index of the shell
    whose volume cell ``c`` belongs to.
    """
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    gmsh.model.add("moby")

    for sh in shells:
        verts, faces = sh["verts"], sh["faces"]
        tag = gmsh.model.addDiscreteEntity(2)
        base = gmsh.model.mesh.getMaxNodeTag()
        gmsh.model.mesh.addNodes(
            2, tag, np.arange(base + 1, base + 1 + len(verts)), verts.ravel()
        )
        gmsh.model.mesh.addElementsByType(tag, 2, [], (faces + base + 1).ravel())

    # Turn the triangle soup into a geometry gmsh can remesh.  The splitting
    # angle matters: a closed surface is not parametrisable as a single patch,
    # and asking for one makes gmsh bisect it until the patches are degenerate.
    gmsh.model.mesh.createTopology()
    gmsh.model.mesh.classifySurfaces(classify_angle, True, True, np.pi)
    gmsh.model.mesh.createGeometry()

    # classifySurfaces works on the whole model, so recover which patch came
    # from which input surface by proximity to the input vertices.
    trees = [cKDTree(sh["verts"]) for sh in shells]
    groups = [[] for _ in shells]
    for dim, tag in gmsh.model.getEntities(2):
        pts = gmsh.model.mesh.getNodes(2, tag, includeBoundary=True)[1].reshape(-1, 3)
        groups[int(np.argmin([t.query(pts)[0].mean() for t in trees]))].append(tag)
    for g, sh in zip(groups, shells):
        if not g:
            raise SystemExit(
                f"shell {sh['name']}/{sh['comp']} lost all its patches during "
                f"surface classification"
            )

    loops = [gmsh.model.geo.addSurfaceLoop(g) for g in groups]
    volumes = [
        gmsh.model.geo.addVolume([loops[i]] + [loops[j] for j in children[i]])
        for i in range(len(shells))
    ]
    gmsh.model.geo.synchronize()

    field = gmsh.model.mesh.field.add("Structured")
    gmsh.model.mesh.field.setString(field, "FileName", bg_file)
    gmsh.model.mesh.field.setNumber(field, "TextFormat", 1)
    gmsh.model.mesh.field.setNumber(field, "SetOutsideValue", 1)
    gmsh.model.mesh.field.setNumber(field, "OutsideValue", size_max)
    gmsh.model.mesh.field.setAsBackgroundMesh(field)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size_min)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size_max)
    # The background field is the only size source; the others would override it.
    for opt in ("Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature",
                "Mesh.MeshSizeExtendFromBoundary"):
        gmsh.option.setNumber(opt, 0)

    gmsh.model.mesh.generate(3)

    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    nodes = coords.reshape(-1, 3)
    index = np.zeros(int(node_tags.max()) + 1, dtype=np.int64)
    index[node_tags.astype(np.int64)] = np.arange(len(node_tags))

    tets, region = [], []
    for i, vol in enumerate(volumes):
        types, _, conn = gmsh.model.mesh.getElements(3, vol)
        for etype, nd in zip(types, conn):
            if etype != 4:  # 4 == 4-node tetrahedron
                continue
            cells = index[nd.astype(np.int64)].reshape(-1, 4)
            tets.append(cells)
            region.append(np.full(len(cells), i, dtype=np.int32))
    gmsh.finalize()

    if not tets:
        raise SystemExit("gmsh produced no tetrahedra")
    return nodes, np.vstack(tets), np.concatenate(region)


# --------------------------------------------------------------------------
# labelling
# --------------------------------------------------------------------------
def voxel_lookup(points, array, h, origin):
    """Value of ``array`` at the voxel containing each point."""
    idx = np.floor((points - origin) / h).astype(np.int64)
    for d in range(3):
        np.clip(idx[:, d], 0, array.shape[d] - 1, out=idx[:, d])
    return array[idx[:, 0], idx[:, 1], idx[:, 2]]


def face_adjacency(tets, weight=None):
    """Cell-to-cell adjacency across shared faces, as a sparse matrix.

    Two tetrahedra are adjacent when they share all three vertices of a face.
    ``weight[c]`` is the cost of entering cell ``c``; passing cell volumes makes
    a shortest path the one that adds the least volume, which is what the repair
    wants -- counting cells instead would happily route through a 1 mm bulk
    element when a chain of 0.3 mm ones is right there.
    """
    n = len(tets)
    faces = tets[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3)
    faces = np.sort(faces, axis=1)
    owner = np.repeat(np.arange(n, dtype=np.int64), 4)

    order = np.lexsort((faces[:, 2], faces[:, 1], faces[:, 0]))
    faces, owner = faces[order], owner[order]
    same = np.all(faces[1:] == faces[:-1], axis=1)
    i, j = owner[:-1][same], owner[1:][same]

    if weight is None:
        data = np.ones(2 * len(i), dtype=np.float64)
    else:
        w = np.asarray(weight, dtype=np.float64)
        data = np.concatenate([0.5 * (w[i] + w[j])] * 2)
    return sp.csr_matrix(
        (data, (np.concatenate([i, j]), np.concatenate([j, i]))), shape=(n, n)
    )


# Cost tiers for the repair.  A bridge prefers bulk cells; entering a cell that
# belongs to another critical structure is allowed but charged heavily, so it
# happens only when a fragment is walled in with no bulk route at all.  A cell
# that has already changed hands once is charged so much more that it never
# changes again, which is what makes the repair rounds terminate.
def repair_connectivity(adj, cell_label, structures, label, report):
    """Make every structure carrying ``label`` a single face-connected set.

    ``structures[label][c]`` identifies which source structure cell ``c``
    belongs to (``-1`` for cells that carry some other label).  Fragments of the
    *same* structure are joined; different structures are never merged, and a
    path is never routed through another critical structure's cells, which would
    merge them.

    For each broken structure: one multi-source Dijkstra from its own cells
    partitions the mesh into territories, the cheapest link across each pair of
    territories becomes a candidate edge, a minimum spanning tree over the
    fragments picks which links to realise, and the cells along those paths are
    relabelled.  Edge weights are cell volumes, so the tree minimises the volume
    added rather than the number of cells.

    The territories have to be computed per structure.  Doing it once for the
    whole label looks cheaper, but then a big structure's territory can sit
    between two fragments of a small one and they never become adjacent, so the
    spanning tree silently leaves the small structure split.

    Each structure's bridge is committed before the next one is routed.  Two
    structures of the same label would otherwise be free to claim the same bulk
    cell, which quietly fuses them into one face-connected set.

    Some fragments cannot be reached at all.  Once the element size approaches
    the voxel size the two vessel trees are resolved finely enough to touch, and
    a cell sampling a vein voxel can end up with nothing but artery cells on all
    four faces -- a rasterisation artefact of the label grid.  Such a fragment
    is *dissolved* into the tissue that encloses it rather than bridged: the
    only way to reach it is to convert its neighbours, which would punch a hole
    in the artery and wire the two trees together, and a false arterio-venous
    shunt is a far worse modelling error than the loss of a cell.  The volume
    given up is reported so that a large one cannot pass unnoticed.

    Returns ``(added, dropped)``: cells relabelled to ``label`` to form bridges,
    and cells that carried ``label`` and were dissolved into their surroundings.
    """
    none = np.empty(0, dtype=np.int64)
    structure = structures[label]
    crit_labels = list(structures)
    owned = np.flatnonzero(cell_label == label)
    if owned.size == 0:
        return none, none

    n_frag, frag_of = csgraph.connected_components(
        adj[owned][:, owned], directed=False
    )
    struct_of_frag = np.zeros(n_frag, dtype=np.int64)
    struct_of_frag[frag_of] = structure[owned]
    uniq, counts = np.unique(struct_of_frag, return_counts=True)
    broken = uniq[counts > 1]
    report(f"    {len(owned):,} cells, {n_frag} fragments over "
           f"{len(uniq)} structures; {len(broken)} structures are split")
    if broken.size == 0:
        return none, none

    added_all, dropped_all = [], []
    for st in broken:
        mine = np.flatnonzero((cell_label == label) & (structure == st))
        n_sub, sub_frag = csgraph.connected_components(
            adj[mine][:, mine], directed=False
        )
        if n_sub < 2:
            continue

        # Paths may use bulk cells and this structure's own cells only.
        forbidden = (np.isin(cell_label, crit_labels) & (cell_label != label))
        blocked = forbidden | ((cell_label == label) & (structure != st))
        keep = np.flatnonzero(~blocked)
        remap = np.full(adj.shape[0], -1, dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        g = adj[keep][:, keep]

        dist, pred, src = csgraph.dijkstra(
            g, directed=False, indices=remap[mine], min_only=True,
            return_predecessors=True,
        )
        # min_only reports the winning source as a graph node id, not as a
        # position in `indices`, so go through the node -> fragment map.
        frag_at_node = np.full(len(keep), -1, dtype=np.int64)
        frag_at_node[remap[mine]] = sub_frag
        territory = np.where(src >= 0, frag_at_node[np.maximum(src, 0)], -1)

        gc = g.tocoo()
        u, v = gc.row, gc.col
        fu, fv = territory[u], territory[v]
        good = (fu >= 0) & (fv >= 0) & (fu != fv)
        sizes = np.bincount(sub_frag, minlength=n_sub)

        if good.any():
            u, v, fu, fv = u[good], v[good], fu[good], fv[good]
            cost = dist[u] + dist[v] + gc.data[good]

            # Cheapest link per fragment pair.  This cannot go through
            # coo_matrix, which *sums* duplicates: the many candidate edges
            # between a pair of territories would add up into a huge cost
            # instead of a minimum.
            pair = np.minimum(fu, fv) * n_sub + np.maximum(fu, fv)
            order = np.lexsort((cost, pair))
            first = np.flatnonzero(
                np.r_[True, pair[order][1:] != pair[order][:-1]]
            )
            rep = order[first]
            fg = sp.coo_matrix(
                (cost[rep], (fu[rep], fv[rep])), shape=(n_sub, n_sub)
            ).tocsr()
            sym = fg.maximum(fg.T)
            n_grp, grp = csgraph.connected_components(sym, directed=False)
            mst = csgraph.minimum_spanning_tree(sym)
        else:
            n_grp = n_sub
            grp = np.arange(n_sub)
            mst = sp.csr_matrix((n_sub, n_sub))
            rep, u, v, fu, fv = (np.empty(0, dtype=np.int64),) * 5

        # The trunk is the group holding the largest fragment; anything the
        # bulk route cannot reach from there is dissolved, not bridged.
        trunk = grp[np.argmax(sizes)]

        path = []
        by_pair = {(min(fu[k], fv[k]), max(fu[k], fv[k])): k for k in rep}
        for a, b in zip(*mst.nonzero()):
            if grp[a] != trunk:
                continue
            k = by_pair.get((min(a, b), max(a, b)))
            if k is None:
                continue
            for node in (u[k], v[k]):
                cur = node
                while cur >= 0 and dist[cur] > 0:
                    path.append(keep[cur])
                    cur = pred[cur]

        # Commit this structure's bridge now, so the next structure sees these
        # cells as taken and cannot route through them.
        if path:
            new = np.unique(np.asarray(path, dtype=np.int64))
            new = new[cell_label[new] != label]
            if new.size:
                cell_label[new] = label
                structure[new] = st
                for other in crit_labels:
                    if other != label:
                        structures[other][new] = -1
                added_all.append(new)

        if n_grp > 1:
            lost = mine[np.isin(sub_frag, np.flatnonzero(grp != trunk))]
            if lost.size:
                dissolve(adj, cell_label, structures, label, lost)
                dropped_all.append(lost)
                report(f"    structure {st}: {len(lost)} cell(s) in "
                       f"{int((grp != trunk).sum())} fragment(s) are enclosed "
                       f"by another critical structure with no route out; "
                       f"dissolved into their surroundings")

    added = np.concatenate(added_all) if added_all else none
    dropped = np.concatenate(dropped_all) if dropped_all else none
    if added.size:
        report(f"    relabelled {len(added):,} cells")
    return added, dropped


def dissolve(adj, cell_label, structures, label, cells):
    """Give ``cells`` back to the tissue around them.

    Each cell takes the commonest label among its face-neighbours that are not
    themselves being dissolved, together with that neighbour's structure id, so
    it does not come back as an unattached cell in the verification.  Cells deep
    inside a dissolved clump have no such neighbour on the first pass and pick
    one up as the clump is eaten from the outside in.
    """
    pending = set(cells.tolist())
    for _ in range(32):
        if not pending:
            break
        settled = []
        for c in list(pending):
            nbr = adj[c].indices
            nbr = nbr[[n not in pending for n in nbr]]
            if nbr.size == 0:
                continue
            vals, cnt = np.unique(cell_label[nbr], return_counts=True)
            new_label = int(vals[np.argmax(cnt)])
            donor = nbr[cell_label[nbr] == new_label][0]
            cell_label[c] = new_label
            for L, arr in structures.items():
                arr[c] = arr[donor] if L == new_label else -1
            settled.append(c)
        if not settled:
            break
        pending.difference_update(settled)
    if pending:
        # Nothing around them to join; leave the label but drop the structure
        # so the verification reports them rather than passing silently.
        for c in pending:
            structures[label][c] = -1


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def main(args):
    comm = MPI.COMM_WORLD
    if comm.size > 1:
        raise SystemExit(
            "generate_mesh_unstructured.py is serial: the geometry, the "
            "labelling and the connectivity repair are global operations. "
            "Run it without mpirun; the mesh it writes is read in parallel."
        )
    log = print
    t0 = time.time()

    labels, h, origin = load_phantom(args.fname, [args.zmin, args.zmax])
    log(f"(nx, ny, nz) = ({labels.shape[0]}, {labels.shape[1]}, {labels.shape[2]})"
        f"  spacing {h} mm")
    labels = add_skin(labels, args.skin_voxels)

    tc = mobyx.TissueComposition.create()
    crit = {name: tc.tissue2label[name] for name in CRITICAL}
    log(f"critical labels: {crit}")

    body = labels > 0
    tumor_all = np.isin(labels, [crit["tumor"], crit["tumor_core"]])
    core = labels == crit["tumor_core"]

    # ---- surfaces ------------------------------------------------------
    min_vox = args.min_structure_voxels
    if min_vox < 0:
        min_vox = max(4, int(np.ceil(args.size_min ** 3 / h.prod())))
    log(f"conforming surfaces (structures under {min_vox} voxels = "
        f"{min_vox*h.prod():.3f} mm^3 are left to voxel tagging):")

    shell_sets, comp_maps = {}, {}
    for name, mask, ds in (("body", body, args.surface_downsample),
                           ("tumor", tumor_all, 1),
                           ("core", core, 1)):
        if not mask.any():
            log(f"  {name:10s} absent from this phantom")
            shell_sets[name], comp_maps[name] = [], np.zeros_like(labels)
            continue
        shell_sets[name], comp_maps[name] = structure_shells(
            mask, h, origin, name, ds, args.smooth_sigma, args.smooth_iters,
            min_vox if name != "body" else 1, log,
        )
    if not shell_sets["body"]:
        raise SystemExit("no body surface could be extracted")

    shells = shell_sets["body"] + shell_sets["tumor"] + shell_sets["core"]
    offset = {"body": 0,
              "tumor": len(shell_sets["body"]),
              "core": len(shell_sets["body"]) + len(shell_sets["tumor"])}
    children = [[] for _ in shells]

    def parent_of(shell, own_map, parent_name):
        """Index of the shell whose component contains ``shell``."""
        vox = tuple(np.argwhere(own_map == shell["comp"])[0])
        target = comp_maps[parent_name][vox]
        for k, cand in enumerate(shell_sets[parent_name]):
            if cand["comp"] == target:
                return offset[parent_name] + k
        return None

    for j, sh in enumerate(shell_sets["tumor"]):
        p = parent_of(sh, comp_maps["tumor"], "body")
        children[p if p is not None else 0].append(offset["tumor"] + j)
    for j, sh in enumerate(shell_sets["core"]):
        p = parent_of(sh, comp_maps["core"], "tumor")
        if p is None:  # its tumour shell was dropped: hang it off the body
            p = parent_of(sh, comp_maps["core"], "body") or 0
        children[p].append(offset["core"] + j)

    depth = ndi.distance_transform_edt(ndi.binary_fill_holes(body), sampling=h)
    if tumor_all.any():
        log(f"  lesion sits {depth[tumor_all].min():.2f} mm below the body "
            f"surface at its closest")

    # ---- size field ----------------------------------------------------
    size, field_h = build_size_field(
        labels, h, list(crit.values()), args.size_min, args.size_max,
        args.size_grading, args.field_block,
    )
    bg = os.path.splitext(args.output)[0] + "_bgfield.dat"
    write_background_field(bg, origin, field_h, size)
    log(f"size field: {size.shape} at {field_h[0]:.2f} mm, "
        f"range {size.min():.3f}..{size.max():.3f} mm")

    # ---- mesh ----------------------------------------------------------
    t = time.time()
    nodes, tets, region = build_mesh(
        shells, children, bg, args.size_min, args.size_max,
        args.classify_angle * np.pi / 180.0, args.verbose,
    )
    log(f"gmsh: {len(tets):,} tetrahedra, {len(nodes):,} nodes "
        f"({time.time()-t:.1f}s)")
    for i, sh in enumerate(shells):
        n = int((region == i).sum())
        log(f"  volume {sh['name']:5s}/{sh['comp']:<3d}: {n:,} cells")
        if n == 0:
            raise SystemExit(
                f"volume {sh['name']}/{sh['comp']} received no cells: its "
                f"surface loop is probably not a single closed shell"
            )

    q = shape_quality(nodes, tets)
    log(f"  quality: min {q.min():.3f}, 1st pct {np.percentile(q, 1):.3f}, "
        f"median {np.median(q):.3f}; {int((q < 0.1).sum())} cells below 0.1")

    # ---- labels --------------------------------------------------------
    centroids = nodes[tets].mean(axis=1)
    cell_label = voxel_lookup(centroids, labels, h, origin).astype(np.int32)

    # Cells in a conforming volume take that volume's label as a geometric
    # fact rather than as a sample of the voxel grid.
    label_of_shell = {"tumor": crit["tumor"], "core": crit["tumor_core"]}
    for i, sh in enumerate(shells):
        if sh["name"] in label_of_shell:
            cell_label[region == i] = label_of_shell[sh["name"]]

    # A cell outside the lesion may still sample a lesion voxel, because the
    # smoothed surface and the voxel staircase do not coincide.  Strip the
    # label there -- but only where the lesion really is meshed, so that a
    # speck too small for its own volume keeps its label and is repaired below.
    conformed = np.zeros_like(body)
    conformed_vox = {}
    for nm in ("tumor", "core"):
        for sh in shell_sets[nm]:
            conformed |= comp_maps[nm] == sh["comp"]
        L = label_of_shell[nm]
        m = np.zeros_like(body)
        for sh in shell_sets[nm]:
            m |= (comp_maps[nm] == sh["comp"]) & (labels == L)
        if m.any():
            conformed_vox[L] = m
    in_lesion_volume = np.zeros(len(tets), dtype=bool)
    for i, sh in enumerate(shells):
        if sh["name"] in label_of_shell:
            in_lesion_volume |= region == i
    stray = (~in_lesion_volume
             & np.isin(cell_label, list(label_of_shell.values()))
             & voxel_lookup(centroids, conformed, h, origin))
    if stray.any():
        other = np.where(conformed, 0, labels)
        _, ind = ndi.distance_transform_edt(other == 0, sampling=h,
                                            return_indices=True)
        idx = np.floor((centroids[stray] - origin) / h).astype(np.int64)
        for d in range(3):
            np.clip(idx[:, d], 0, labels.shape[d] - 1, out=idx[:, d])
        cell_label[stray] = other[tuple(ind[d][idx[:, 0], idx[:, 1], idx[:, 2]]
                                        for d in range(3))]
        log(f"  {int(stray.sum()):,} cells outside the lesion sampled a lesion "
            f"voxel; reassigned to the surrounding tissue")

    # ---- face connectivity ---------------------------------------------
    t = time.time()
    volumes = cell_volumes(nodes, tets)
    adj = face_adjacency(tets, weight=volumes)
    log(f"dual graph: {adj.nnz//2:,} shared faces, weighted by cell volume "
        f"({time.time()-t:.1f}s)")

    # Structures are the 26-connected components of the label in the voxel
    # data; cells inside a conforming volume belong to that volume instead.
    CONFORMED_BASE = 1 << 20

    def structures_for(name, L):
        comps, n_comp = ndi.label(
            labels == L, structure=ndi.generate_binary_structure(3, 3)
        )
        ids = np.where(cell_label == L,
                       voxel_lookup(centroids, comps, h, origin), -1)
        # A cell can carry the label without its centroid landing in a voxel of
        # that label: the stray sweep relabels by nearest voxel and the
        # conforming override labels by geometry.  Such a cell would come back
        # as structure 0, which is neither a real structure nor the -1 that
        # means "not mine", and the verification counts it as an orphan.  Put it
        # with the nearest component instead.
        loose = (cell_label == L) & (ids == 0)
        if loose.any() and n_comp > 0:
            _, ind = ndi.distance_transform_edt(comps == 0, sampling=h,
                                                return_indices=True)
            idx = np.floor((centroids[loose] - origin) / h).astype(np.int64)
            for d in range(3):
                np.clip(idx[:, d], 0, labels.shape[d] - 1, out=idx[:, d])
            ids[loose] = comps[tuple(ind[d][idx[:, 0], idx[:, 1], idx[:, 2]]
                                     for d in range(3))]
        for i, sh in enumerate(shells):
            if label_of_shell.get(sh["name"]) == L:
                ids[region == i] = CONFORMED_BASE + i
        return ids.astype(np.int64), n_comp

    # Structure identity has to be *carried* from here on, not recomputed: a
    # bridge cell added by the repair sits in bulk voxels, so looking its
    # structure up in the voxel data afterwards would report it as a stray.
    structures = {}
    for name, L in crit.items():
        structures[L], n_comp = structures_for(name, L)
        log(f"  {name} (label {L}): {n_comp} structures in the voxel data")
        if not (cell_label == L).any():
            log("    no cells carry this label -- below the mesh resolution")
            continue
        # A voxel component counts as represented if some cell samples it or
        # if it lies inside a conforming volume built for this label.
        comps, _ = ndi.label(labels == L,
                             structure=ndi.generate_binary_structure(3, 3))
        owned = cell_label == L
        covered = np.zeros(n_comp + 1, dtype=bool)
        sampled = voxel_lookup(centroids[owned], comps, h, origin)
        covered[sampled[sampled > 0]] = True
        if L in conformed_vox:
            inside = np.unique(comps[conformed_vox[L]])
            covered[inside[inside > 0]] = True
        missing = n_comp - int(covered[1:].sum())
        if missing > 0:
            log(f"    {missing} structures have no cell of their own and are "
                f"absent from the mesh at this element size")

    # Repair, label by label.  Order matters only in that a bridge claimed by
    # an earlier label is bulk no longer, which is the intended first-come rule.
    total_added = total_dropped = 0
    for name, L in crit.items():
        if not (cell_label == L).any():
            continue
        log(f"  {name} (label {L}):")
        added, dropped = repair_connectivity(adj, cell_label, structures, L, log)
        if len(added):
            log(f"    added {volumes[added].sum():.3f} mm^3 "
                f"({100*volumes[added].sum()/max(vox_volume(labels, L, h), 1e-12):.1f}% "
                f"of the structure's voxel volume)")
        if len(dropped):
            log(f"    gave up {volumes[dropped].sum():.4f} mm^3 "
                f"({100*volumes[dropped].sum()/max(vox_volume(labels, L, h), 1e-12):.2f}% "
                f"of the structure's voxel volume) to dissolved fragments")
        total_added += len(added)
        total_dropped += len(dropped)
    log(f"connectivity repair: {total_added:,} cells relabelled"
        + (f", {total_dropped:,} dissolved" if total_dropped else "")
        + " in total")

    # ---- verify --------------------------------------------------------
    log("verification (face-connected components per structure):")
    ok = True
    for name, L in crit.items():
        owned = np.flatnonzero(cell_label == L)
        if owned.size == 0:
            log(f"  --   {name:11s} not represented in the mesh")
            continue
        # The guarantee is per structure: every structure's cells must form
        # exactly one face-connected set.  Comparing totals would let a split
        # structure hide behind a structure that lost all its cells.
        n_frag, frag = csgraph.connected_components(
            adj[owned][:, owned], directed=False
        )
        ids = structures[L][owned]
        split = sum(len(np.unique(frag[ids == st])) > 1
                    for st in np.unique(ids))
        orphan = int((ids <= 0).sum())
        good = split == 0 and orphan == 0
        ok &= good
        vox = (labels == L).sum() * h.prod()
        got = cell_volumes(nodes, tets[owned]).sum()
        log(f"  {'OK  ' if good else 'FAIL'} {name:11s} {len(owned):>7,} cells, "
            f"{len(np.unique(ids)):>4} structures in {n_frag:>4} "
            f"face-components, {split} still split"
            + (f", {orphan} orphaned" if orphan else "")
            + f"; volume {got:7.2f} mm^3 (voxels {vox:7.2f})")
        merged = len(np.unique(ids)) - n_frag
        if merged > 0:
            log(f"       {merged} pair(s) of distinct structures ended up "
                f"face-adjacent; each is still internally connected")
    if not ok:
        raise SystemExit("face-connectivity repair did not converge")

    # ---- write ---------------------------------------------------------
    el = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    msh = dmesh.create_mesh(comm, tets, ufl.Mesh(el), nodes)
    perm = msh.topology.original_cell_index
    tdim = msh.topology.dim
    imap = msh.topology.index_map(tdim)
    n_local = imap.size_local + imap.num_ghosts
    tags = dmesh.meshtags(msh, tdim, np.arange(n_local, dtype=np.int32),
                          cell_label[perm[:n_local]].astype(np.int32))
    tags.name = "c_labels"

    log(f"Number of elements:  {len(tets)}")
    log(f"Number of vertices:  {len(nodes)}")
    msh.topology.create_connectivity(tdim, tdim)
    with XDMFFile(msh.comm, args.output, "w") as fid:
        fid.write_mesh(msh)
        fid.write_meshtags(tags, msh.geometry)
    log(f"wrote {args.output} ({time.time()-t0:.1f}s total)")


def shape_quality(nodes, tets):
    """Normalised inradius quality, 1 for a regular tetrahedron, 0 for a sliver."""
    p = nodes[tets]
    e = [p[:, i] - p[:, j] for i, j in ((1, 0), (2, 0), (3, 0),
                                        (2, 1), (3, 1), (3, 2))]
    vol = np.abs(np.einsum("ij,ij->i", e[0], np.cross(e[1], e[2]))) / 6.0
    area = sum(
        0.5 * np.linalg.norm(np.cross(p[:, b] - p[:, a], p[:, c] - p[:, a]), axis=1)
        for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    )
    rms = np.sqrt(sum(np.sum(ei ** 2, axis=1) for ei in e) / 6.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(2.0 * np.sqrt(6.0) * (3.0 * vol / area) / rms)


def vox_volume(labels, L, h):
    """Volume a label occupies in the voxel data, mm^3."""
    return float((labels == L).sum() * h.prod())


def cell_volumes(nodes, tets):
    """Signed-magnitude volume of every tetrahedron."""
    p = nodes[tets]
    return np.abs(np.einsum(
        "ij,ij->i", p[:, 1] - p[:, 0],
        np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))) / 6.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate an unstructured tetrahedral mesh with gmsh",
        fromfile_prefix_chars="@",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-f", "--fname", default="phantom_anatomy_0.h5")
    parser.add_argument("-o", "--output", default="moby_mesh_unstructured.xdmf")
    parser.add_argument("--zmin", default=140, type=int)
    parser.add_argument("--zmax", default=410, type=int)
    parser.add_argument("--skin-voxels", default=1, type=int,
                        help="thickness of the skin shell, in voxels")
    parser.add_argument("--size-min", default=0.15, type=float,
                        help="element size at a critical structure, mm")
    parser.add_argument("--size-max", default=0.50, type=float,
                        help="element size in bulk tissue, mm")
    parser.add_argument("--size-grading", default=0.55, type=float,
                        help="growth of element size per mm of distance")
    parser.add_argument("--field-block", default=4, type=int,
                        help="block-min coarsening of the background size field")
    parser.add_argument("--surface-downsample", default=2, type=int,
                        help="voxel coarsening for the body surface only")
    parser.add_argument("--smooth-sigma", default=0.8, type=float,
                        help="Gaussian smoothing of the mask before marching cubes")
    parser.add_argument("--smooth-iters", default=12, type=int,
                        help="Taubin smoothing passes on the extracted surface")
    parser.add_argument("--min-structure-voxels", default=-1, type=int,
                        help="smallest component meshed as its own volume "
                             "(-1: derive from --size-min)")
    parser.add_argument("--classify-angle", default=40.0, type=float,
                        help="patch-splitting angle for gmsh surface classification, deg")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="let gmsh print its own progress")
    main(parser.parse_args())
