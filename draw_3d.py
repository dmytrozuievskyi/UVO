import time
import bpy
import bmesh
import gpu
from bpy.app.handlers import persistent
from gpu_extras.batch import batch_for_shader
from mathutils import Color
from . import utils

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
    changed_meshes = set()
    geometry_changed = False
    
    for u in depsgraph.updates:
        if isinstance(u.id, bpy.types.Mesh):
            changed_meshes.add(u.id.name)
            if u.is_updated_geometry:
                geometry_changed = True
        elif isinstance(u.id, bpy.types.Object) and u.id.type == 'MESH':
            changed_meshes.add(u.id.name)
            if u.id.data:
                changed_meshes.add(u.id.data.name)
            if u.is_updated_geometry:
                geometry_changed = True
                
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
        return
    
    ptr = space.as_pointer()
    state = _viewport_states.setdefault(ptr, ViewportState())
    state.stretch_enabled = not state.stretch_enabled
    
    context.area.tag_redraw()
    
    # Ensure update is triggered
    from . import draw
    if state.stretch_enabled:
        draw.update_batches_safe(context)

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
    for ptr, state in _viewport_states.items():
        if not state.enabled:
            continue
        # Find the space by pointer
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type != 'VIEW_3D':
                    continue
                for space in area.spaces:
                    if space.type == 'VIEW_3D' and space.as_pointer() == ptr:
                        _apply_native_seam_mode(space, state, context)

def _cleanup_stale_viewports():
    """Remove viewport states for spaces that no longer exist."""
    live_ptrs = set()
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    for space in area.spaces:
                        if space.type == 'VIEW_3D':
                            live_ptrs.add(space.as_pointer())
    except Exception:
        return
    
    stale = [ptr for ptr in _viewport_states if ptr not in live_ptrs]
    for ptr in stale:
        del _viewport_states[ptr]

def _extract_3d_boundary_edges(obj, bm, uv_layer):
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
        if edge.hide:
            continue
            
        if len(edge.link_faces) < 2:
            # Mesh boundary edge -> always a UV boundary
            co1 = mw @ edge.verts[0].co
            co2 = mw @ edge.verts[1].co
            if edge == active_edge:
                coords = act_coords
            elif edge.select:
                coords = sel_coords
            else:
                coords = unsel_coords
            coords.append(((co1.x, co1.y, co1.z), (co2.x, co2.y, co2.z)))
            continue
        
        if len(edge.link_faces) != 2:
            continue  # non-manifold with 3+ faces, skip
        
        f1, f2 = edge.link_faces[0], edge.link_faces[1]
        
        # Find the loops on this edge for each face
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
            continue
        
        # Compare UV coordinates on both sides of the edge
        uv1a = l1[uv_layer].uv
        uv1b = l1.link_loop_next[uv_layer].uv
        uv2a = l2[uv_layer].uv
        uv2b = l2.link_loop_next[uv_layer].uv
        
        UV_EPS = 1e-4
        match = (
            (abs(uv1a.x - uv2a.x) < UV_EPS and abs(uv1a.y - uv2a.y) < UV_EPS and
             abs(uv1b.x - uv2b.x) < UV_EPS and abs(uv1b.y - uv2b.y) < UV_EPS) or
            (abs(uv1a.x - uv2b.x) < UV_EPS and abs(uv1a.y - uv2b.y) < UV_EPS and
             abs(uv1b.x - uv2a.x) < UV_EPS and abs(uv1b.y - uv2a.y) < UV_EPS)
        )
        
        if not match:
            co1 = mw @ edge.verts[0].co
            co2 = mw @ edge.verts[1].co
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
                
                t_extract_start = time.perf_counter()
                unsel, sel, act = _extract_3d_boundary_edges(obj, bm_copy, uv_layer)
                t_extract_end = time.perf_counter()
                
                segs = (len(unsel) + len(sel) + len(act)) // 2
                total_segments += segs
                
                cache = _seam_cache.setdefault(obj.name, {})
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
            from . import stretch
            stretch.draw_3d(props_3d, context)
        except Exception as e:
            utils.log_error("draw_3d stretch", e)
        finally:
            gpu.state.depth_mask_set(True)
            gpu.state.blend_set('NONE')

    if not seam_active:
        return

    # Get preferences
    prefs = context.preferences.addons[__package__].preferences
    color = (*prefs.seams_3d_color, prefs.seams_3d_opacity)

    theme = context.preferences.themes[0]
    edge_width = getattr(theme.view_3d, 'edge_width', 1)
    pixel_size = utils.get_pixel_size(context)
    style = prefs.seams_3d_style

    # Get the appropriate shader
    shader = _get_shader()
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

_shader_solid = None

def _create_biased_solid_shader():
    info = gpu.types.GPUShaderCreateInfo()
    iface = gpu.types.GPUStageInterfaceInfo("seam_3d_iface")
    iface.smooth('FLOAT', "v_side_px")

    info.vertex_in(0, 'VEC3', "pos_a")
    info.vertex_in(1, 'VEC3', "pos_b")
    info.vertex_in(2, 'VEC2', "corner")
    info.vertex_out(iface)
    info.fragment_out(0, 'VEC4', "fragColor")
    info.push_constant('MAT4', "ModelViewMatrix")
    info.push_constant('MAT4', "ProjectionMatrix")
    info.push_constant('VEC4', "outer_color")
    info.push_constant('VEC4', "inner_color")
    info.push_constant('VEC2', "viewport_size")
    info.push_constant('FLOAT', "outer_width")
    info.push_constant('FLOAT', "inner_width")
    info.push_constant('FLOAT', "depth_bias_multiplier")
    info.vertex_source("""
void main() {
    vec4 va = ModelViewMatrix * vec4(pos_a, 1.0);
    vec4 vb = ModelViewMatrix * vec4(pos_b, 1.0);

    bool is_persp = abs(ProjectionMatrix[3][3]) < 0.001;

    if (is_persp) {
        float z_near = -1e-4;
        if (va.z > z_near && vb.z > z_near) {
            v_side_px = 0.0;
            gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
            return;
        }
        if (va.z > z_near) {
            float t = (z_near - va.z) / (vb.z - va.z);
            va = mix(va, vb, t);
        } else if (vb.z > z_near) {
            float t = (z_near - vb.z) / (va.z - vb.z);
            vb = mix(vb, va, t);
        }

        float da = max(length(va.xyz), 1e-5);
        va.xyz -= (va.xyz / da) * (da * 0.001 + 0.0008) * depth_bias_multiplier;
        float db = max(length(vb.xyz), 1e-5);
        vb.xyz -= (vb.xyz / db) * (db * 0.001 + 0.0008) * depth_bias_multiplier;
    }

    vec4 ca = ProjectionMatrix * va;
    vec4 cb = ProjectionMatrix * vb;

    if (!is_persp) {
        float z_bias = (0.002 * depth_bias_multiplier) * ProjectionMatrix[2][2];
        ca.z += z_bias;
        cb.z += z_bias;
    }

    vec2 ndc_a = ca.xy / ca.w;
    vec2 ndc_b = cb.xy / cb.w;
    vec2 half_vp = viewport_size * 0.5;
    vec2 screen_a = ndc_a * half_vp;
    vec2 screen_b = ndc_b * half_vp;
    vec2 dir = screen_b - screen_a;
    float seg_len = length(dir);
    vec2 nrm = (seg_len > 1e-4) ? vec2(-dir.y, dir.x) / seg_len : vec2(0.0, 1.0);

    float half_quad = (outer_width + 1.0) * 0.5;
    v_side_px = corner.y * half_quad;

    vec4 clip_pos = (corner.x < 0.5) ? ca : cb;
    vec2 offset_px = nrm * v_side_px;
    clip_pos.xy += (offset_px / half_vp) * clip_pos.w;
    gl_Position = clip_pos;
}
""")
    info.fragment_source("""
void main() {
    float d = abs(v_side_px);
    float half_outer = outer_width * 0.5;
    float outer_alpha = 1.0 - smoothstep(half_outer - 0.5, half_outer + 0.5, d);
    if (outer_alpha <= 0.001) {
        discard;
    }

    vec4 col = outer_color;
    if (inner_width > 0.0) {
        float half_inner = inner_width * 0.5;
        float inner_mix = 1.0 - smoothstep(half_inner - 0.5, half_inner + 0.5, d);
        col = mix(outer_color, inner_color, inner_mix);
    }
    fragColor = vec4(col.rgb, col.a * outer_alpha);
}
""")
    return gpu.shader.create_from_info(info)

def _get_shader():
    """Return the cached 3D shader."""
    global _shader_solid
    
    if _shader_solid is None:
        _shader_solid = _create_biased_solid_shader()
        
    return _shader_solid

def any_viewport_active():
    """Return True if any viewport has the seams overlay enabled."""
    return any(s.enabled for s in _viewport_states.values())

def invalidate_3d_boundaries():
    """Clear cached 3D boundary data for all objects (forces re-extraction)."""
    for cache in _seam_cache.values():
        cache['seam_3d_coords_unsel'] = None
        cache['seam_3d_coords_sel'] = None
        cache['seam_3d_coords_act'] = None
        cache['seam_3d_batch_unsel'] = None
        cache['seam_3d_batch_sel'] = None
        cache['seam_3d_batch_act'] = None

def invalidate_3d_batches():
    """Clear only GPU batch objects (keeps coord data). Forces batch rebuild on next draw."""
    for cache in _seam_cache.values():
        cache['seam_3d_batch_unsel'] = None
        cache['seam_3d_batch_sel'] = None
        cache['seam_3d_batch_act'] = None

def tag_3d_redraw():
    """Tag all 3D viewports with active overlay for redraw."""
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    for space in area.spaces:
                        if space.type == 'VIEW_3D' and (is_active_in_space(space) or is_stretch_active_in_space(space)):
                            area.tag_redraw()
                            break
    except Exception:
        pass

def register():
    global _draw_handler_3d
    _draw_handler_3d = bpy.types.SpaceView3D.draw_handler_add(
        draw_callback_3d, (), 'WINDOW', 'POST_VIEW'
    )
    if _depsgraph_update_handler_3d not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_depsgraph_update_handler_3d)

def unregister():
    global _draw_handler_3d, _shader_solid
    
    # Restore native seams in all viewports before removing handler
    _restore_all_native_seams()
    
    if _draw_handler_3d is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handler_3d, 'WINDOW')
        _draw_handler_3d = None
        
    if _depsgraph_update_handler_3d in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_depsgraph_update_handler_3d)
    
    _viewport_states.clear()
    _seam_cache.clear()
    _shader_solid = None

def _restore_all_native_seams():
    """On addon disable/unregister, restore ALL saved native seam states."""
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type != 'VIEW_3D':
                    continue
                for space in area.spaces:
                    if space.type != 'VIEW_3D':
                        continue
                    ptr = space.as_pointer()
                    state = _viewport_states.get(ptr)
                    if state and state.native_seams_saved:
                        space.overlay.show_edge_seams = state.native_seams_original
                        state.native_seams_saved = False
    except Exception:
        pass
