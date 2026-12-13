from . import utils
import gpu
from gpu_extras.batch import batch_for_shader
from . import stretch

_VERT_SRC = """
void main() {
    fragColor = color;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
"""

_FRAG_SRC = """
void main() {
    float a = fragColor.a;
    if (transparent_gray == 0) {
        a = 1.0;
    }
    outColor = vec4(fragColor.rgb, a * opacity);
}
"""

_shader = None

def _get_shader():
    global _shader
    if _shader is not None:
        return _shader

    try:
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4',  "ModelViewProjectionMatrix")
        info.push_constant('FLOAT', "opacity")
        info.push_constant('INT', "transparent_gray")
        info.vertex_in(0, 'VEC3', "pos")
        info.vertex_in(1, 'VEC4', "color")
        vert_out = gpu.types.GPUStageInterfaceInfo("stretch_heatmap_iface")
        vert_out.smooth('VEC4', "fragColor")
        info.vertex_out(vert_out)
        info.fragment_out(0, 'VEC4', "outColor")
        info.vertex_source(_VERT_SRC)
        info.fragment_source(_FRAG_SRC)
        _shader = gpu.shader.create_from_info(info)
    except Exception as e:
        utils.log_error("stretch_heatmap_shader", e)
        _shader = None

    return _shader


def clear():
    global _shader
    _shader = None


def draw(batch, opacity, transparent_gray=False):
    shader = _get_shader()
    if shader and batch:
        try:
            shader.bind()
            shader.uniform_float("opacity", opacity)
            shader.uniform_int("transparent_gray", 1 if transparent_gray else 0)
            batch.draw(shader)
        except Exception as e:
            utils.log_error("stretch_heatmap", e)


def build_batch_from_precomputed(coords, colors):
    """Build GPU batch from pre-computed worker data (no math, just batch_for_shader)."""
    shader = _get_shader()
    if shader is None:
        return None
    if not coords:
        return False
    try:
        return batch_for_shader(shader, 'TRIS', {"pos": coords, "color": colors})
    except Exception as e:
        utils.log_error("stretch_heatmap_precomputed", e)
        return None
