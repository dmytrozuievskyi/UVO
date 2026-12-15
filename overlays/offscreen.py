import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from .. import utils
from . import shaders

_offscreen            = None    # gpu.types.GPUOffScreen
_offscreen_size       = (0, 0)
_offscreen_dirty      = True
_offscreen_batch      = None    # (verts, uvs, idxs) raw quad data
_offscreen_comp_batch = None    # compiled GPUBatch for composite quad (cached)
_last_view_matrix     = None    # snapshot for pan/zoom detection

GRAY_STEP         = 0.4
OVERLAP_THRESHOLD = 0.6


def _ensure(width, height):
    global _offscreen, _offscreen_size, _offscreen_batch, _offscreen_dirty
    global _offscreen_comp_batch
    if _offscreen is not None and _offscreen_size == (width, height):
        return
    if _offscreen is not None:
        try:
            _offscreen.free()
        except Exception:
            pass
    _offscreen            = gpu.types.GPUOffScreen(width, height)
    _offscreen_size       = (width, height)
    _offscreen_dirty      = True
    _offscreen_comp_batch = None
    # Fullscreen NDC quad [-1,1] → UV [0,1]
    verts = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    uvs   = [(0.0, 0.0),   (1.0, 0.0),  (1.0, 1.0), (0.0, 1.0)]
    idxs  = [(0, 1, 2), (0, 2, 3)]
    _offscreen_batch = (verts, uvs, idxs)


def mark_dirty():
    global _offscreen_dirty
    _offscreen_dirty = True


def check_view_matrix():
    """Returns True if the UV editor view has changed (pan/zoom) since last call."""
    global _last_view_matrix
    cur = tuple(tuple(row) for row in gpu.matrix.get_projection_matrix())
    if cur != _last_view_matrix:
        _last_view_matrix = cur
        return True
    return False


def _append_tris_channel(coords, colors, tris, color):
    for tri in tris:
        for v in tri:
            coords.append((v[0], v[1], 0.0))
            colors.append(color)


def render(red_tris, base_shader, gray_value=GRAY_STEP, blue_groups=None, force=False):
    """Draw overlap island tris into offscreen R (cross) and G/B (self) channels.

    Uses ADDITIVE blend — pixels covered by 2+ tris in the same channel exceed threshold.
    """
    global _offscreen_dirty

    region = bpy.context.region
    if region:
        _ensure(region.width, region.height)

    bg0 = blue_groups[0] if blue_groups and len(blue_groups) >= 1 else None
    bg1 = blue_groups[1] if blue_groups and len(blue_groups) >= 2 else None
    has_blue = bool(bg0 or bg1)
    has_any  = bool(red_tris) or has_blue

    if not _offscreen or not has_any:
        _offscreen_dirty = False
        return

    if not _offscreen_dirty and not force:
        return

    blue_count = (len(bg0) if bg0 else 0) + (len(bg1) if bg1 else 0)
    utils.log("offscreen", f"render: red_tris={len(red_tris)}, blue_tris={blue_count}, size={_offscreen_size}")

    coords = []
    colors = []
    if red_tris:
        _append_tris_channel(coords, colors, red_tris, (gray_value, 0.0, 0.0, 1.0))
    if bg0:
        _append_tris_channel(coords, colors, bg0, (0.0, gray_value, 0.0, 1.0))
    if bg1:
        _append_tris_channel(coords, colors, bg1, (0.0, 0.0, gray_value, 1.0))

    with _offscreen.bind():
        fb = gpu.state.active_framebuffer_get()
        fb.clear(color=(0.0, 0.0, 0.0, 0.0))
        gpu.state.blend_set('ADDITIVE')
        gpu.state.depth_test_set('NONE')
        if coords:
            batch = batch_for_shader(base_shader, 'TRIS', {"pos": coords, "color": colors})
            base_shader.bind()
            batch.draw(base_shader)
        gpu.state.blend_set('NONE')

    _offscreen_dirty = False


def composite(opacity, threshold=OVERLAP_THRESHOLD):
    """Composite offscreen texture over the viewport — blue/red where channels exceed threshold."""
    if not _offscreen or not _offscreen_batch:
        return False

    sh = shaders.get_composite()
    if sh is None:
        utils.log("shader", "unavailable — overlap fill skipped")
        return False

    global _offscreen_comp_batch
    if _offscreen_comp_batch is None:
        verts, uvs, idxs = _offscreen_batch
        _offscreen_comp_batch = batch_for_shader(
            sh, 'TRIS', {"pos": verts, "uv": uvs}, indices=idxs
        )
    gpu.state.blend_set('ALPHA')
    sh.bind()
    sh.uniform_sampler("image", _offscreen.texture_color)
    sh.uniform_float("opacity", opacity)
    sh.uniform_float("threshold", threshold)
    _offscreen_comp_batch.draw(sh)
    return True


def render_and_composite(red_tris, blue_groups, base_shader, opacity,
                         gray_value=GRAY_STEP, threshold=OVERLAP_THRESHOLD):
    """Render and composite red cross-overlap + non-colliding blue self-overlap groups."""
    if not blue_groups or len(blue_groups) <= 2:
        render(red_tris, base_shader, gray_value, blue_groups)
        composite(opacity, threshold)
        return

    render(red_tris, base_shader, gray_value, blue_groups[:2], force=True)
    composite(opacity, threshold)
    for k in range(2, len(blue_groups), 2):
        render([], base_shader, gray_value, blue_groups[k:k + 2], force=True)
        composite(opacity, threshold)
    mark_dirty()


def free():
    """Release all GPU resources. Call on addon unregister."""
    global _offscreen, _offscreen_size, _offscreen_dirty
    global _offscreen_batch, _offscreen_comp_batch, _last_view_matrix
    if _offscreen is not None:
        try:
            _offscreen.free()
        except Exception:
            pass
    _offscreen            = None
    _offscreen_size       = (0, 0)
    _offscreen_dirty      = True
    _offscreen_batch      = None
    _offscreen_comp_batch = None
    _last_view_matrix     = None