import math
import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from . import utils

_shader = None

_VERT_SRC = """
void main()
{
    v_uv = realUV;
    v_heatColor = heatColor;
    vec4 view_pos = ModelViewMatrix * vec4(pos, 1.0);
    
    bool is_persp = abs(ProjectionMatrix[3][3]) < 0.001;
    
    if (is_persp) {
        float actual_dist = length(view_pos.xyz);
        float bias = (actual_dist * 0.0006 + 0.0005);
        vec3 view_dir = view_pos.xyz / actual_dist;
        view_pos.xyz -= view_dir * bias;
        gl_Position = ProjectionMatrix * view_pos;
    } else {
        gl_Position = ProjectionMatrix * view_pos;
        gl_Position.z += 0.001 * ProjectionMatrix[2][2];
    }
}
"""

_FRAG_SRC = """
void main()
{
    vec2 fuv = floor(v_uv * divisions * vec2(1.0, aspect_y));
    float checker = mod(fuv.x + fuv.y, 2.0);
    int cell = (checker > 0.5) ? 1 : 0;
    
    vec3 colDark  = vec3(0.0453, 0.0453, 0.0453);
    vec3 colLight = vec3(0.1008, 0.1008, 0.1008);
    vec3 col = (cell == 1) ? colLight : colDark;
    
    if (use_tint == 1) {
        float tint = v_heatColor.a;
        vec3 targetColor = (cell == 1) ? v_heatColor.rgb : (v_heatColor.rgb * 0.5);
        float mixFactor = min(tint * 1.5, 0.75);
        col = mix(col, targetColor, mixFactor);
    }
    
    fragColor = vec4(col, opacity);
}
"""

def _get_shader():
    """Compile and cache the 3D stretch checker GPU shader."""
    global _shader
    if _shader is None:
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4',  "ModelViewMatrix")
        info.push_constant('MAT4',  "ProjectionMatrix")
        info.push_constant('FLOAT', "opacity")
        info.push_constant('FLOAT', "divisions")
        info.push_constant('INT',   "use_tint")
        info.push_constant('FLOAT', "aspect_y")
        
        info.vertex_in(0, 'VEC3', "pos")
        info.vertex_in(1, 'VEC2', "realUV")
        info.vertex_in(2, 'VEC4', "heatColor")
        
        vert_out = gpu.types.GPUStageInterfaceInfo("stretch_3d_checker_iface")
        vert_out.smooth('VEC2', "v_uv")
        vert_out.smooth('VEC4', "v_heatColor")
        info.vertex_out(vert_out)
        
        info.fragment_out(0, 'VEC4', "fragColor")
        
        info.vertex_source(_VERT_SRC)
        info.fragment_source(_FRAG_SRC)
        _shader = gpu.shader.create_from_info(info)
    return _shader


def draw(stretch_3d_cache, opacity, context, use_tint=False):
    """Draw the 3D stretch checker overlay across active edit objects."""
    try:
        shader = _get_shader()
        shader.bind()
        shader.uniform_float("opacity", opacity)
        shader.uniform_int("use_tint", 1 if use_tint else 0)

        pixel_size = utils.get_pixel_size(context)
        logical_height = max(1.0, float(context.region.height)) / pixel_size

        base_mv = gpu.matrix.get_model_view_matrix()
        base_proj = gpu.matrix.get_projection_matrix()
        shader.uniform_float("ModelViewMatrix", base_mv)
        shader.uniform_float("ProjectionMatrix", base_proj)

        is_persp = abs(base_proj[3][3]) < 0.001
        proj_y = max(abs(base_proj[1][1]), 1e-4)
        if is_persp:
            view_dist = 10.0
            if hasattr(context, 'region_data') and hasattr(context.region_data, 'view_distance'):
                view_dist = max(float(context.region_data.view_distance), 1e-4)
            world_height = (2.0 * view_dist) / proj_y
        else:
            world_height = 2.0 / proj_y

        logical_px_per_meter = logical_height / max(world_height, 1e-6)
        target_cell_px = 40.0

        for obj_name, cache in stretch_3d_cache.items():
            batch_key = 'batch_checker'
            if cache.get(batch_key) is None:
                if not cache.get('world_coords') or not cache.get('uv_coords') or not cache.get('checker_colors'):
                    continue
                cache[batch_key] = batch_for_shader(
                    shader, 'TRIS',
                    {
                        "pos": cache['world_coords'], 
                        "realUV": cache['uv_coords'],
                        "heatColor": cache['checker_colors']
                    }
                )
            
            obj = context.scene.objects.get(obj_name)
            if obj:
                res_x = 2048.0
                res_y = 2048.0
                target_texel = 0.0
                if hasattr(obj, 'uv_id_props'):
                    res_x = max(1.0, float(obj.uv_id_props.tex_res_x))
                    res_y = max(1.0, float(obj.uv_id_props.tex_res_y))
                    target_texel = float(obj.uv_id_props.stretch_internal_texel)
                aspect_y = res_y / res_x

                if target_texel > 0.0:
                    uv_per_meter = target_texel / res_x
                else:
                    uv_area = cache.get('total_uv_area', 0.0)
                    surf_area = cache.get('total_surf_area', 0.0)
                    if uv_area > 1e-12 and surf_area > 1e-12:
                        uv_per_meter = math.sqrt((uv_area / surf_area) * aspect_y)
                    else:
                        uv_per_meter = 1.0

                logical_px_per_uv = logical_px_per_meter / max(uv_per_meter, 1e-6)
                raw_divisions = logical_px_per_uv / target_cell_px
                divisions = 2.0 ** math.floor(math.log2(max(raw_divisions, 1.0)))
                divisions = max(1.0, min(divisions, 4096.0))

                shader.uniform_float("divisions", divisions)
                shader.uniform_float("aspect_y", aspect_y)
                cache[batch_key].draw(shader)

    except Exception as e:
        utils.log_error("stretch_3d_checker", e)


def clear():
    """Release the cached 3D checker shader on unregister."""
    global _shader
    _shader = None
