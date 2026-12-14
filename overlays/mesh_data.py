import bmesh
import struct
import time

from .. import utils
from . import intersect


def uv_hash(bm, uv_layer):
    _pack = struct.pack
    h = 0
    for face in bm.faces:
        if face.hide:
            continue
        for loop in face.loops:
            uv = loop[uv_layer].uv
            h = (h * 1000003 ^ hash(_pack('2f', uv.x, uv.y))) & 0xFFFFFFFFFFFFFFFF
    return h


def geo_hash(bm, eval_verts=None):
    _pack = struct.pack
    h = 0
    for face in bm.faces:
        if face.hide:
            continue
        for loop in face.loops:
            v_idx = loop.vert.index
            if eval_verts is not None and v_idx < len(eval_verts):
                x, y, z = eval_verts[v_idx]
            else:
                x, y, z = loop.vert.co.x, loop.vert.co.y, loop.vert.co.z
            h = (h * 1000003 ^ hash(_pack('3d', float(x), float(y), float(z)))) & 0xFFFFFFFFFFFFFFFF
    return h


def mesh_connected_groups(bm):
    """Group faces by 3D edge connectivity, ignoring UV seams."""
    visited = set()
    groups  = []
    for seed in bm.faces:
        if seed.index in visited:
            continue
        group = set()
        stack = [seed]
        visited.add(seed.index)
        group.add(seed.index)
        while stack:
            curr = stack.pop()
            for edge in curr.edges:
                for lf in edge.link_faces:
                    if lf.index not in visited:
                        visited.add(lf.index)
                        group.add(lf.index)
                        stack.append(lf)
        groups.append(group)
    return groups


def build_connected_id_coords(islands, topo_groups, group_offset, total_global_groups, alpha):
    """Build per-island UV ID triangle coords/colors from 3D-connected face groups."""
    face_to_color = {}
    for gi, group in enumerate(topo_groups):
        col = utils.get_distinct_color(
            group_offset + gi, total_global_groups, seed_offset=0.0, alpha=alpha
        )
        for fidx in group:
            face_to_color[fidx] = col

    coords, colors = [], []
    for isle in islands:
        if not isle.tris:
            continue
        col = None
        for fidx in getattr(isle, 'face_indices', ()):
            col = face_to_color.get(fidx)
            if col:
                break
        if not col:
            continue
        for tri in isle.tris:
            for v in tri:
                coords.append((v[0], v[1], 0.0))
                colors.append(col)
    return coords, colors


def build_obj_data(obj, uv_id_mode, uv_id_alpha,
                   cached=None, obj_index=0, total_objs=1,
                   use_eval_verts=False, context=None):
    """Build or cache-check per-object UV islands and metadata for Edit Mode."""
    _t_start = time.perf_counter()
    if obj.mode != 'EDIT':
        return None, None, None, None, None, None, None, None, False
    bm_copy = None
    try:
        bm_live = bmesh.from_edit_mesh(obj.data)
        bm_copy = bm_live.copy()
    except Exception:
        return None, None, None, None, None, None, None, None, False

    _t_copy = time.perf_counter()
    utils.log("timing_build", f"bm.copy: {(_t_copy - _t_start)*1000:.1f}ms")

    current_uv_hash = None
    current_geo_hash = None
    try:
        bm_copy.faces.ensure_lookup_table()
        bm_copy.edges.ensure_lookup_table()
        bm_copy.edges.index_update()
        bm_copy.verts.ensure_lookup_table()
        bm_copy.verts.index_update()
        if len(bm_copy.faces) == 0:
            return None, None, None, None, None, None, None, None, False

        face_count = len(bm_copy.faces)
        vert_count = len(bm_copy.verts)
        eval_verts = None
        topo_modified = False
        if use_eval_verts and context is not None:
            dg = context.evaluated_depsgraph_get()
            eval_verts, topo_modified = utils.get_eval_verts_if_matching(
                obj, vert_count, face_count, depsgraph=dg
            )

        uv_layer         = bm_copy.loops.layers.uv.verify()
        current_uv_hash  = uv_hash(bm_copy, uv_layer)
        current_geo_hash = geo_hash(bm_copy, eval_verts)

        _t_hash = time.perf_counter()
        utils.log("timing_build", f"_hashes: {(_t_hash - _t_copy)*1000:.1f}ms")

        uv_same   = cached and cached.get('hash') == current_uv_hash
        geo_same  = cached and cached.get('geo_hash') == current_geo_hash
        geo_dirty = cached.get('_geo_dirty', False) if cached else False
        utils.log("id_cache", f"{obj.name}: uv_same={uv_same} geo_same={geo_same} dirty={geo_dirty} cur_geo={current_geo_hash} cached_geo={cached.get('geo_hash') if cached else 'N/A'}")
        if uv_same and geo_same:
            if geo_dirty:
                # False alarm: depsgraph reported geometry changed but hash is identical.
                # Clear dirty flag and skip expensive island extraction.
                cached['_geo_dirty'] = False
                utils.log("id_cache", f"{obj.name}: false alarm — hash unchanged, clearing dirty")
            else:
                utils.log("id_cache", f"{obj.name}: hit (uv={current_uv_hash}, geo={current_geo_hash})")
            return (current_uv_hash, current_geo_hash), None, None, None, None, None, None, None, topo_modified

        obj_seed = utils.get_string_hash(obj.name)
        islands  = intersect.extract_islands(
            bm_copy, uv_layer, uv_id_alpha, obj_seed, utils, obj.name, obj.matrix_world, eval_verts
        )

        _t_extract = time.perf_counter()
        utils.log("timing_build", f"extract_islands: {(_t_extract - _t_hash)*1000:.1f}ms")

        utils.log("id_extract", (
            f"{obj.name}: {len(islands)} islands, "
            f"{sum(len(i.tris) for i in islands)} tris, "
            f"{sum(len(i.boundary_segs) for i in islands)} boundary_segs"
        ))

        topo_groups = None
        if uv_id_mode == 'CONNECTED':
            if (cached and geo_same
                    and cached.get('face_count') == face_count
                    and cached.get('topo_groups') is not None):
                topo_groups = cached['topo_groups']
            else:
                try:
                    topo_groups = mesh_connected_groups(bm_copy)
                except Exception:
                    topo_groups = [set(f.index for f in bm_copy.faces)]

        coords, colors = [], []

        if uv_same and not geo_same:
            # 3D position changed, but UVs didn't. We can reuse UV ID colours from cache.
            if cached and cached.get('id_coords'):
                coords = cached['id_coords']
                colors = cached['id_rgba']

        if not coords and uv_id_mode == 'OBJECT':
            obj_col = utils.get_distinct_color(
                obj_index, total_objs, seed_offset=0.0, alpha=uv_id_alpha
            )
            for isle in islands:
                for tri in isle.tris:
                    for v in tri:
                        coords.append((v[0], v[1], 0.0))
                        colors.append(obj_col)

        _t_groups = time.perf_counter()
        utils.log("timing_build", f"groups_and_coords: {(_t_groups - _t_extract)*1000:.1f}ms")

        # Batch compilation is deferred to draw_callback for safety during file load
        return (current_uv_hash, current_geo_hash), None, islands, list(coords), list(colors), face_count, topo_groups, vert_count, topo_modified

    except Exception as e:
        utils.log("build", f"error ({obj.name}): {e}")
        return (current_uv_hash, current_geo_hash), None, None, None, None, None, None, None, False
    finally:
        if bm_copy:
            bm_copy.free()
