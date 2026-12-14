import time
import bpy
import bmesh
import gpu
from bpy.app.handlers import persistent
from gpu_extras.batch import batch_for_shader
from mathutils import Color, Vector
from .. import utils
from . import shaders
from . import stretch

# Module-level state
_viewport_states = {}   # {space_ptr: ViewportState}
_draw_handler_3d = None  # single SpaceView3D draw handler (always registered)
_seam_cache = {}        # {obj_name: {coords_unsel, coords_sel, coords_act, batch_unsel, batch_sel, batch_act}}


@persistent
def _depsgraph_update_handler_3d(scene, depsgraph):
    if not any_viewport_active():
        return
        
    if bpy.context.mode != 'EDIT_MESH':
        if _seam_cache:
            _seam_cache.clear()
        return
        
    # Check if this update needs extraction
    geometry_changed, changed_meshes = utils.collect_depsgraph_mesh_updates(depsgraph, geometry_only=False)
                
    if not changed_meshes:
        return
        
    reason = "geometry" if geometry_changed else "selection"
    _safe_update_seam_data(bpy.context, reason=reason, changed_meshes=changed_meshes)
    tag_3d_redraw()

class ViewportState:
    """Per-viewport overlay state."""
    __slots__ = ('enabled', 'stretch_enabled', 'native_seams_saved', 'native_seams_original')
    
    def __init__(self):
        self.enabled = False
        self.stretch_enabled = False
        self.native_seams_saved = False     # whether we've saved the native state
        self.native_seams_original = True   # the user's original show_edge_seams value

def toggle_viewport(context):
    """Toggle the 3D seams overlay for the current viewport only."""
    space = context.space_data
    if space is None or space.type != 'VIEW_3D':
        return
    
    ptr = space.as_pointer()
    state = _viewport_states.setdefault(ptr, ViewportState())
    state.enabled = not state.enabled
    
    if state.enabled:
        _apply_native_seam_mode(space, state, context)
    else:
        _restore_native_seams(space, state)
    
    # Ensure 3D boundary data exists in cache
    _ensure_3d_boundary_data(context)
    context.area.tag_redraw()

def toggle_stretch_viewport(context):
    """Toggle the 3D stretch overlay for the current viewport only."""
    space = context.space_data
    if space is None or space.type != 'VIEW_3D':
        return False

    ptr = space.as_pointer()
    state = _viewport_states.setdefault(ptr, ViewportState())
    state.stretch_enabled = not state.stretch_enabled

    context.area.tag_redraw()
    return state.stretch_enabled

def is_active_in_space(space):
    """Check if the seam overlay is enabled in the given SpaceView3D."""
    if space is None or space.type != 'VIEW_3D':
        return False
    state = _viewport_states.get(space.as_pointer())
    return state is not None and state.enabled

def is_stretch_active_in_space(space):
    """Check if the stretch overlay is enabled in the given SpaceView3D."""
    if space is None or space.type != 'VIEW_3D':
        return False
    state = _viewport_states.get(space.as_pointer())
    return state is not None and state.stretch_enabled

def any_viewport_stretch_active():
    """True if ANY 3D viewport has the stretch overlay enabled."""
    return any(s.stretch_enabled for s in _viewport_states.values())


def has_hidden_seams(obj_names=None) -> bool:
    """Return True if any active 3D seam object is hidden due to incompatible cage modifiers."""
    if obj_names is None:
        return any(c.get('seams_hidden', False) for c in _seam_cache.values())
    return any(
        _seam_cache.get(name, {}).get('seams_hidden', False)
        for name in obj_names
    )

def _apply_native_seam_mode(space, state, context):
    """Apply OVERLAY or OVERRIDE mode to native seams for this viewport."""
    props = context.scene.uv_3d_seam_props
    
    is_drawing = not props.is_muted and getattr(space.overlay, 'show_overlays', False)
    
    if props.seams_3d_mode == 'OVERRIDE' and is_drawing:
        if not state.native_seams_saved:
            state.native_seams_original = space.overlay.show_edge_seams
            state.native_seams_saved = True
        space.overlay.show_edge_seams = False
    else:  # OVERLAY or not drawing
        _restore_native_seams(space, state)

def _restore_native_seams(space, state):
    """Restore the user's original native seam visibility."""
    if state.native_seams_saved:
        space.overlay.show_edge_seams = state.native_seams_original
        state.native_seams_saved = False

def sync_native_seams_all(context):
    """Re-apply native seam mode across all active viewports (called on mode change)."""
    for _, space in utils.iter_spaces('VIEW_3D', context):
        state = _viewport_states.get(space.as_pointer())
        if state and state.enabled:
            _apply_native_seam_mode(space, state, context)

def _cleanup_stale_viewports():
    """Remove viewport states for spaces that no longer exist."""
    if not getattr(bpy.context, 'window_manager', None):
        return
    live_ptrs = {space.as_pointer() for _, space in utils.iter_spaces('VIEW_3D')}
    stale = [ptr for ptr in _viewport_states if ptr not in live_ptrs]
    for ptr in stale:
        del _viewport_states[ptr]

def _extract_3d_boundary_edges(obj, bm, uv_layer, eval_verts=None):
    """Extract world-space coordinates of edges that lie on UV island boundaries.
    
    An edge is a UV boundary if:
    - It has < 2 linked faces (mesh boundary -> always a UV boundary), OR
    - The UV coordinates on the two sides don't match (UV split)
    
    Returns: (unselected_coords, selected_coords, active_coords)
    """
    mw = obj.matrix_world
    unsel_coords = []
    sel_coords = []
    act_coords = []
    
    active_edge = None
    if bm.select_history:
        active_elem = bm.select_history.active
        if isinstance(active_elem, bmesh.types.BMEdge):
            active_edge = active_elem
            
    for edge in bm.edges:
        if edge.hide or not utils.is_uv_boundary_edge(edge, uv_layer):
            continue

        v0, v1 = edge.verts[0], edge.verts[1]
        if eval_verts is not None and v0.index < len(eval_verts) and v1.index < len(eval_verts):
            co1 = mw @ Vector(eval_verts[v0.index])
            co2 = mw @ Vector(eval_verts[v1.index])
        else:
            co1 = mw @ v0.co
            co2 = mw @ v1.co
        if edge == active_edge:
            coords = act_coords
        elif edge.select:
            coords = sel_coords
        else:
            coords = unsel_coords
        coords.append(((co1.x, co1.y, co1.z), (co2.x, co2.y, co2.z)))

    return unsel_coords, sel_coords, act_coords

_is_extracting = False

def _safe_update_seam_data(context, reason="unknown", changed_meshes=None):
    """Re-extract 3D seam boundary data using safe BMesh copies."""
    global _is_extracting
    if _is_extracting:
        return
    _is_extracting = True
    
    try:
        total_work_ms = 0.0
        total_segments = 0
        obj_count = 0
        
        for obj in context.scene.objects:
            if obj.type != 'MESH' or obj.mode != 'EDIT':
                continue
                
            # If we know which meshes changed, only update those
            # (unless it's a toggle, then we check if it's in cache)
            if changed_meshes is not None and obj.name not in changed_meshes and obj.data.name not in changed_meshes:
                if obj.name in _seam_cache:
                    continue
            
            t_obj_start = time.perf_counter()
            bm_copy = None
            try:
                bm_live = bmesh.from_edit_mesh(obj.data)
                
                t_copy_start = time.perf_counter()
                bm_copy = bm_live.copy()
                t_copy_end = time.perf_counter()
                
                uv_layer = bm_copy.loops.layers.uv.verify()
                bm_copy.edges.ensure_lookup_table()
                bm_copy.verts.index_update()
                eval_verts, topo_modified = utils.get_eval_verts_if_matching(
                    obj, len(bm_copy.verts), len(bm_copy.faces)
                )
                any_cage, all_cage = utils.get_edit_modifier_cage_state(obj)
                if not any_cage:
                    # Edit wireframe is on the unmodified base cage (v.co).
                    seam_eval_verts = None
                    seams_hidden = False
                elif not topo_modified and all_cage:
                    # Pure deform modifier(s) with On Cage active: edit wireframe matches eval_verts.
                    seam_eval_verts = eval_verts
                    seams_hidden = False
                else:
                    # Topology-changing modifier with On Cage active, or partial-cage stack.
                    seam_eval_verts = None
                    seams_hidden = True

                t_extract_start = time.perf_counter()
                if seams_hidden:
                    unsel, sel, act = [], [], []
                else:
                    unsel, sel, act = _extract_3d_boundary_edges(
                        obj, bm_copy, uv_layer, seam_eval_verts
                    )
                t_extract_end = time.perf_counter()
                
                segs = (len(unsel) + len(sel) + len(act)) // 2
                total_segments += segs
                
                cache = _seam_cache.setdefault(obj.name, {})
                cache['seams_hidden'] = seams_hidden
                cache['seam_3d_coords_unsel'] = unsel
                cache['seam_3d_coords_sel'] = sel
                cache['seam_3d_coords_act'] = act
                cache['seam_3d_batch_unsel'] = None
                cache['seam_3d_batch_sel'] = None
                cache['seam_3d_batch_act'] = None
                
                t_obj_end = time.perf_counter()
                obj_ms = (t_obj_end - t_obj_start) * 1000
                total_work_ms += obj_ms
                obj_count += 1
                utils.log("timing_build", f"seams_3d ({reason}) '{obj.name}': copy={(t_copy_end - t_copy_start)*1000:.1f}ms, extract={(t_extract_end - t_extract_start)*1000:.1f}ms, total={obj_ms:.1f}ms ({segs} segs)")
            except Exception:
                pass
            finally:
                if bm_copy is not None:
                    bm_copy.free()
                    
        if obj_count > 0:
            utils.log("timing_build", f"seams_3d ({reason}) Done: {obj_count} obj(s), {total_segments} segs, work={total_work_ms:.1f}ms")
    finally:
        _is_extracting = False

def _ensure_3d_boundary_data(context):
    """Populates seam data for cached objects that lack it."""
    _safe_update_seam_data(context, reason="toggle")

def draw_callback_3d():
    """SpaceView3D POST_VIEW draw callback. Runs once per viewport per frame."""
    context = bpy.context
    space = context.space_data
    
    seam_active = is_active_in_space(space)
    stretch_active = is_stretch_active_in_space(space)
    
    # Per-viewport activation check
    if not seam_active and not stretch_active:
        return
    
    # Must be in Edit Mode
    if context.mode != 'EDIT_MESH':
        return
        
    if not hasattr(space, 'overlay') or not space.overlay.show_overlays:
        return
        
    props_3d = context.scene.uv_3d_seam_props
    if props_3d.is_muted:
        return
    
    # Periodic stale viewport cleanup (cheap, small dict)
    _cleanup_stale_viewports()
    
    if stretch_active:
        try:
            gpu.state.depth_test_set('LESS_EQUAL')
            gpu.state.depth_mask_set(False)
            gpu.state.blend_set('ALPHA')
            gpu.state.face_culling_set('NONE')
            stretch.draw_3d(props_3d, context)
        except Exception as e:
            utils.log_error("draw_3d stretch", e)
        finally:
            gpu.state.depth_mask_set(True)
            gpu.state.blend_set('NONE')

    if not seam_active:
        return

    # Get preferences
    prefs = utils.get_addon_prefs(context)
    if prefs is None:
        return
    color = (*prefs.seams_3d_color, prefs.seams_3d_opacity)

    theme = context.preferences.themes[0]
    edge_width = getattr(theme.view_3d, 'edge_width', 1)
    pixel_size = utils.get_pixel_size(context)
    style = prefs.seams_3d_style

    # Get the appropriate shader
    shader = shaders.get_seam_3d()
    if shader is None:
        return

    try:
        # Depth Testing & X-Ray
        if space.shading.show_xray:
            gpu.state.depth_test_set('NONE')
        else:
            gpu.state.depth_test_set('LESS_EQUAL')

        gpu.state.depth_mask_set(False)
        gpu.state.face_culling_set('NONE')
        gpu.state.blend_set('ALPHA')
        shader.bind()
        shader.uniform_float("ModelViewMatrix", gpu.matrix.get_model_view_matrix())
        shader.uniform_float("ProjectionMatrix", gpu.matrix.get_projection_matrix())
        shader.uniform_float("viewport_size", (
            max(1.0, float(context.region.width)),
            max(1.0, float(context.region.height)),
        ))

        color_unsel = color

        # For selected, shift hue by 60 degrees
        c_sel = Color((color_unsel[0], color_unsel[1], color_unsel[2]))
        h, s, v = c_sel.hsv
        c_sel.hsv = ((h + (60.0 / 360.0)) % 1.0, s, v)
        color_sel = (c_sel.r, c_sel.g, c_sel.b, color_unsel[3])

        # For active, keep the desaturated almost-white look
        color_act = (
            color_unsel[0] * 0.1 + 0.9,
            color_unsel[1] * 0.1 + 0.9,
            color_unsel[2] * 0.1 + 0.9,
            color_unsel[3]
        )

        def draw_batch(cache_key, batch_key, outer_col, inner_col, outer_w, inner_w, depth_mult=1.0):
            shader.uniform_float("outer_color", outer_col)
            shader.uniform_float("inner_color", inner_col)
            shader.uniform_float("outer_width", float(outer_w))
            shader.uniform_float("inner_width", float(inner_w))
            shader.uniform_float("depth_bias_multiplier", depth_mult)

            for name, cache in _seam_cache.items():
                if cache.get('seams_hidden'):
                    continue
                coords = cache.get(cache_key)
                if not coords:
                    continue

                batch = cache.get(batch_key)
                if batch is None:
                    pos_a = []
                    pos_b = []
                    corners = []
                    indices = []
                    for idx, (co1, co2) in enumerate(coords):
                        base = idx * 4
                        pos_a.extend((co1, co1, co1, co1))
                        pos_b.extend((co2, co2, co2, co2))
                        corners.extend(((0.0, -1.0), (0.0, 1.0), (1.0, 1.0), (1.0, -1.0)))
                        indices.append((base, base + 1, base + 2))
                        indices.append((base, base + 2, base + 3))
                    if pos_a:
                        batch = batch_for_shader(
                            shader, 'TRIS',
                            {"pos_a": pos_a, "pos_b": pos_b, "corner": corners},
                            indices=indices,
                        )
                    else:
                        batch = False  # Use False to cache empty state
                    cache[batch_key] = batch

                if batch:
                    batch.draw(shader)

        outer_width = float((edge_width * 2) + 1) * pixel_size
        inner_width = float(edge_width) * pixel_size

        if style == 'OUTLINE':
            wire_color = (*theme.view_3d.wire_edit[:3], color_unsel[3])
            sel_color = (*theme.view_3d.edge_mode_select[:3], color_sel[3])
            act_color = (*theme.view_3d.editmesh_active[:3], color_act[3])

            draw_batch('seam_3d_coords_unsel', 'seam_3d_batch_unsel', color_unsel, wire_color, outer_width, inner_width)
            draw_batch('seam_3d_coords_sel', 'seam_3d_batch_sel', color_unsel, sel_color, outer_width, inner_width)
            draw_batch('seam_3d_coords_act', 'seam_3d_batch_act', color_unsel, act_color, outer_width, inner_width)
        else:
            no_inner = (0.0, 0.0, 0.0, 0.0)
            draw_batch('seam_3d_coords_unsel', 'seam_3d_batch_unsel', color_unsel, no_inner, outer_width, 0.0)
            draw_batch('seam_3d_coords_sel', 'seam_3d_batch_sel', color_sel, no_inner, outer_width, 0.0)
            draw_batch('seam_3d_coords_act', 'seam_3d_batch_act', color_act, no_inner, outer_width, 0.0)

    except Exception as e:
        utils.log_error("draw_3d seams", e)
    finally:
        gpu.state.depth_mask_set(True)
        gpu.state.blend_set('NONE')
        gpu.state.depth_test_set('LESS_EQUAL')

def any_viewport_active():
    """Return True if any viewport has the seams overlay enabled."""
    return any(s.enabled for s in _viewport_states.values())

def tag_3d_redraw():
    """Tag all 3D viewports with active overlay for redraw."""
    tagged = set()
    for area, space in utils.iter_spaces('VIEW_3D'):
        ptr = area.as_pointer()
        if ptr not in tagged and (is_active_in_space(space) or is_stretch_active_in_space(space)):
            area.tag_redraw()
            tagged.add(ptr)

def register():
    global _draw_handler_3d
    _draw_handler_3d = bpy.types.SpaceView3D.draw_handler_add(
        draw_callback_3d, (), 'WINDOW', 'POST_VIEW'
    )
    if _depsgraph_update_handler_3d not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_depsgraph_update_handler_3d)

def unregister():
    global _draw_handler_3d
    
    # Restore native seams in all viewports before removing handler
    _restore_all_native_seams()
    
    if _draw_handler_3d is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handler_3d, 'WINDOW')
        _draw_handler_3d = None
        
    if _depsgraph_update_handler_3d in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_depsgraph_update_handler_3d)
    
    _viewport_states.clear()
    _seam_cache.clear()

def _restore_all_native_seams():
    """On addon disable/unregister, restore ALL saved native seam states."""
    for _, space in utils.iter_spaces('VIEW_3D'):
        state = _viewport_states.get(space.as_pointer())
        if state and state.native_seams_saved:
            space.overlay.show_edge_seams = state.native_seams_original
            state.native_seams_saved = False
