import colorsys
import sys
import traceback

ADDON_PACKAGE = __package__


def get_addon_module():
    """Return the root extension module (safe to call from nested subpackages)."""
    return sys.modules.get(ADDON_PACKAGE)


def get_addon_prefs(context=None):
    """Return UVOAddonPreferences for the extension, or None if unavailable."""
    import bpy as _bpy
    ctx = context if context is not None else _bpy.context
    addon = ctx.preferences.addons.get(ADDON_PACKAGE)
    return addon.preferences if addon else None


def make_pair_key(name_a: str, name_b: str) -> tuple[str, str]:
    """Return canonical sorted object-pair key for cross-object caches."""
    return (name_a, name_b) if name_a <= name_b else (name_b, name_a)

_HUE_MIN  = 0.06   # avoid red at both wheel ends — conflicts with error overlays
_HUE_MAX  = 0.94
_HUE_SPAN = _HUE_MAX - _HUE_MIN

_SAT_EVEN = 0.85
_SAT_ODD  = 0.55
_VAL      = 0.90


def get_distinct_color(index, total, seed_offset=0.0, alpha=0.5):
    """Return RGBA for island/object `index` out of `total`.

    Hue slots are interleaved (evens take the first half, odds the second)
    so consecutive islands are always ~half the wheel apart, preventing
    adjacent similar colours. Saturation alternates to double capacity.
    """
    n = max(total, 1)
    half = (n + 1) // 2
    slot = (index // 2) if (index % 2 == 0) else (half + index // 2)

    h_norm = (slot / n + seed_offset) % 1.0
    h = _HUE_MIN + h_norm * _HUE_SPAN
    s = _SAT_EVEN if (index % 2 == 0) else _SAT_ODD

    r, g, b = colorsys.hsv_to_rgb(h, s, _VAL)
    return (r, g, b, alpha)


def get_string_hash(s):
    # 24-bit polynomial rolling hash → ~16M slots, negligible collisions.
    h = 0
    for ch in s:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFFFFFFFFFF
    return (h & 0xFFFFFF) / 0x1000000


_last = {}
_errors_printed = set()


_cached_debug = None

def _debug_enabled() -> bool:
    global _cached_debug
    if _cached_debug is not None:
        return _cached_debug
    try:
        prefs = get_addon_prefs()
        if prefs is None:
            return False
        _cached_debug = getattr(prefs, 'debug', False)
        return _cached_debug
    except Exception:
        # Running outside Blender (worker subprocess) — always log.
        return True


def log(key: str, msg: str) -> None:
    """Print [UVO] <key>: <msg> only when debug is on AND msg changed."""
    if not _debug_enabled():
        return
    if _last.get(key) == msg:
        return
    _last[key] = msg
    print(f"[UVO] {key}: {msg}")


def log_clear() -> None:
    """Reset dedup state on unregister."""
    global _cached_debug
    _cached_debug = None
    _last.clear()
    _errors_printed.clear()

def log_error(key: str, e: Exception) -> None:
    """Print [UVO] <key> error: <e> and traceback only once to avoid console spam."""
    if key not in _errors_printed:
        print(f"[UVO] {key} error: {e}")
        traceback.print_exc()
        _errors_printed.add(key)


def get_pixel_size(context) -> float:
    """Return OS display pixel scaling factor (2.0 on Retina/HiDPI, 1.0 on standard displays)."""
    try:
        return max(1.0, float(context.preferences.system.pixel_size))
    except Exception:
        return 1.0


def is_uv_boundary_edge(edge, uv_layer, uv_eps=1e-4) -> bool:
    """Return True if a BMesh edge lies on a mesh boundary or UV split."""
    if len(edge.link_faces) < 2:
        return True
    if len(edge.link_faces) != 2:
        return False

    f1, f2 = edge.link_faces[0], edge.link_faces[1]
    l1 = l2 = None
    for loop in f1.loops:
        if loop.edge == edge:
            l1 = loop
            break
    for loop in f2.loops:
        if loop.edge == edge:
            l2 = loop
            break
    if l1 is None or l2 is None:
        return False

    uv1a = l1[uv_layer].uv
    uv1b = l1.link_loop_next[uv_layer].uv
    uv2a = l2[uv_layer].uv
    uv2b = l2.link_loop_next[uv_layer].uv

    match = (
        (abs(uv1a.x - uv2a.x) < uv_eps and abs(uv1a.y - uv2a.y) < uv_eps and
         abs(uv1b.x - uv2b.x) < uv_eps and abs(uv1b.y - uv2b.y) < uv_eps) or
        (abs(uv1a.x - uv2b.x) < uv_eps and abs(uv1a.y - uv2b.y) < uv_eps and
         abs(uv1b.x - uv2a.x) < uv_eps and abs(uv1b.y - uv2a.y) < uv_eps)
    )
    return not match


def _iter_areas(context=None):
    """Yield every UI area across all open windows (or active screen)."""
    try:
        import bpy as _bpy
        ctx = context if context is not None else _bpy.context
        wm = getattr(ctx, 'window_manager', None)
        if wm is not None:
            for window in wm.windows:
                for area in window.screen.areas:
                    yield area
        elif getattr(ctx, 'screen', None) is not None:
            for area in ctx.screen.areas:
                yield area
    except Exception:
        return


def iter_spaces(space_type: str, context=None):
    """Yield (area, space) pairs for every space matching `space_type`."""
    try:
        for area in _iter_areas(context):
            if area.type != space_type:
                continue
            for space in area.spaces:
                if space.type == space_type:
                    yield area, space
    except Exception:
        return


def tag_areas_redraw(area_types=None, context=None) -> None:
    """Tag matching UI areas across all windows for redraw (`None` = all types)."""
    if isinstance(area_types, str):
        area_types = (area_types,)
    try:
        for area in _iter_areas(context):
            if area_types is None or area.type in area_types:
                area.tag_redraw()
    except Exception:
        pass


def collect_depsgraph_mesh_updates(depsgraph, geometry_only=False):
    """Collect mesh/object updates from a depsgraph; returns (geometry_changed, names)."""
    import bpy as _bpy
    geometry_changed = False
    changed_names = set()
    for u in depsgraph.updates:
        if geometry_only and not u.is_updated_geometry:
            continue
        is_mesh = isinstance(u.id, _bpy.types.Mesh)
        is_mesh_obj = isinstance(u.id, _bpy.types.Object) and u.id.type == 'MESH'
        if not is_mesh and not is_mesh_obj:
            continue
        if u.is_updated_geometry:
            geometry_changed = True
        if is_mesh:
            changed_names.add(u.id.name)
        else:
            if not geometry_only:
                changed_names.add(u.id.name)
            if u.id.data:
                changed_names.add(u.id.data.name)
    return geometry_changed, changed_names


def aabbs_overlap(a, b, eps=0.0) -> bool:
    """Return True if two 2D AABBs (mn_u, mn_v, mx_u, mx_v) overlap within `eps`."""
    return not (
        a[2] < b[0] - eps or b[2] < a[0] - eps or
        a[3] < b[1] - eps or b[3] < a[1] - eps
    )


def segments_intersect(a1, a2, b1, b2, eps=1e-6, det_eps=1e-12) -> bool:
    """Return True if two 2D segments strictly cross in their interiors."""
    rx = a2[0] - a1[0]
    ry = a2[1] - a1[1]
    sx = b2[0] - b1[0]
    sy = b2[1] - b1[1]
    rxs = rx * sy - ry * sx
    if abs(rxs) < det_eps:
        return False
    qpx = b1[0] - a1[0]
    qpy = b1[1] - a1[1]
    t = (qpx * sy - qpy * sx) / rxs
    u = (qpx * ry - qpy * rx) / rxs
    return eps < t < 1.0 - eps and eps < u < 1.0 - eps


def get_eval_verts_if_matching(obj, bm_vert_count, bm_face_count=None, depsgraph=None):
    """Return (eval_verts_or_None, topo_changed) for an Edit Mode mesh.

    - Evaluated mesh has 0 verts (no separate Edit Mode eval mesh): (None, False).
    - Vertex or polygon count differs from bm (Subsurf/Mirror/Bevel/Triangulate/GeoNodes): (None, True).
    - Exact 1:1 match (normal mesh or pure deform modifier): (Nx3 float32 ndarray, False).
    """
    import bpy as _bpy
    import numpy as _numpy
    try:
        dg = depsgraph if depsgraph is not None else _bpy.context.evaluated_depsgraph_get()
        mesh = obj.evaluated_get(dg).data
        ev_verts = len(mesh.vertices)
        if ev_verts == 0:
            return None, False
        if ev_verts != bm_vert_count:
            return None, True
        if bm_face_count is not None and len(mesh.polygons) != bm_face_count:
            return None, True
        arr = _numpy.empty((ev_verts * 3,), dtype=_numpy.float32)
        mesh.vertices.foreach_get('co', arr)
        return arr.reshape(-1, 3), False
    except Exception:
        return None, False


def get_edit_modifier_cage_state(obj) -> tuple[bool, bool]:
    """Inspect active Edit Mode modifiers on `obj`.

    Returns ``(any_on_cage, all_on_cage)`` across modifiers with both
    ``show_viewport`` and ``show_in_editmode`` enabled. When there are no
    active Edit Mode modifiers, returns ``(False, False)``.
    """
    active_mods = [
        m for m in obj.modifiers
        if getattr(m, 'show_viewport', True) and getattr(m, 'show_in_editmode', False)
    ]
    if not active_mods:
        return False, False
    any_cage = any(getattr(m, 'show_on_cage', False) for m in active_mods)
    all_cage = all(getattr(m, 'show_on_cage', False) for m in active_mods)
    return any_cage, all_cage
