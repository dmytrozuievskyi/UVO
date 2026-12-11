import bpy


def _sync_draw(context):
    from . import draw

    space = context.space_data
    props = context.scene.uv_id_props

    native_on  = (
        space is not None
        and hasattr(space, 'overlay')
        and space.overlay.show_overlays
    )
    addon_on   = not props.is_muted
    any_active = props.show_uv_id or props.show_intersect or props.show_padding or props.show_stretch

    should_draw = native_on and addon_on and any_active

    if should_draw:
        if not draw.draw_handler:
            draw.draw_handler = bpy.types.SpaceImageEditor.draw_handler_add(
                draw.draw_callback, (), 'WINDOW', 'POST_VIEW'
            )
        draw.update_batches_safe(context)
    else:
        if draw.draw_handler:
            bpy.types.SpaceImageEditor.draw_handler_remove(draw.draw_handler, 'WINDOW')
            draw.draw_handler = None
        
        draw._cancel_result_poller()
        
        # When disabling (not just muting), clear caches.
        if not props.is_muted:
            draw._obj_cache.clear()
            draw._intersect_batches['hatch']   = None
            draw._intersect_batches['checker'] = None

    draw._tag_redraw()


def update_mute(self, context):
    _sync_draw(context)


def update_uv_id(self, context):

    from . import draw
    draw.full_refresh(context)
    _sync_draw(context)


def update_uv_id_opacity(self, context):
    """Opacity only — swap alpha in cached batches, no reclassification."""
    from . import draw
    if not self.is_muted and self.show_uv_id:
        draw._rebuild_id_opacity(self)
    draw._tag_redraw()


def update_intersect_opacity(self, context):
    """Intersect opacity only — recolour cached hatch geometry, no reclassification."""
    from . import draw
    if not self.is_muted and self.show_intersect:
        draw._rebuild_intersect_opacity(self)
    draw._tag_redraw()


def update_show_uv_id(self, context):
    _sync_draw(context)


def update_intersect(self, context):
    _sync_draw(context)


def update_intersect_settings(self, context):

    from . import draw
    draw.full_refresh(context)
    _sync_draw(context)


def update_padding(self, context):
    _sync_draw(context)


def update_padding_settings(self, context):
    from . import draw
    props = context.scene.uv_id_props
    if props.show_padding and not props.is_muted:
        draw._rebuild_padding_batches(props)
    if context.screen:
        for area in context.screen.areas:
            if area.type == 'IMAGE_EDITOR':
                area.tag_redraw()


_is_syncing_tex = False


def _propagate_tex_res(self, context):
    """Copy texture resolution from active object to all other selected objects."""
    global _is_syncing_tex
    if _is_syncing_tex:
        return
    _is_syncing_tex = True
    try:
        active = context.active_object
        for obj in context.selected_objects:
            if obj != active and hasattr(obj, 'uv_id_props'):
                op = obj.uv_id_props
                op.tex_res_x = self.tex_res_x
                op.tex_res_y = self.tex_res_y
                op.tex_res_linked = self.tex_res_linked
    finally:
        _is_syncing_tex = False


def _sync_tex_cache_and_rebuild(self, context):
    """Sync all object tex_w/tex_h caches then rebuild padding & stretch."""
    from . import draw
    for obj in context.scene.objects:
        if obj.name in draw._obj_cache and hasattr(obj, 'uv_id_props'):
            draw._obj_cache[obj.name]['tex_w'] = float(obj.uv_id_props.tex_res_x)
            draw._obj_cache[obj.name]['tex_h'] = float(obj.uv_id_props.tex_res_y)

    update_padding_settings(self, context)

    props = context.scene.uv_id_props
    if props.show_stretch:
        from . import stretch
        stretch.rebuild(props, draw._obj_cache, context)
        draw._tag_redraw()


def update_tex_res_x(self, context):
    if _is_syncing_tex:
        return
    if self.tex_res_linked:
        self.tex_res_y = self.tex_res_x
    _propagate_tex_res(self, context)
    _sync_tex_cache_and_rebuild(self, context)


def update_tex_res_y(self, context):
    if _is_syncing_tex:
        return
    _propagate_tex_res(self, context)
    _sync_tex_cache_and_rebuild(self, context)


def update_stretch(self, context):
    _sync_draw(context)


def update_stretch_mode(self, context):
    from . import draw
    draw._tag_redraw()


def update_stretch_opacity(self, context):

    from . import draw
    draw._tag_redraw()


_is_updating_texel = False
_texel_timer_fn = None

def _do_texel_update():
    global _texel_timer_fn
    _texel_timer_fn = None
    if bpy.context:
        from . import draw, stretch
        props = bpy.context.scene.uv_id_props
        
        # Update cache so stretch reads the latest object properties
        for obj in bpy.context.scene.objects:
            if obj.name in draw._obj_cache and hasattr(obj, 'uv_id_props'):
                draw._obj_cache[obj.name]['tex_w'] = float(obj.uv_id_props.tex_res_x)
                draw._obj_cache[obj.name]['tex_h'] = float(obj.uv_id_props.tex_res_y)
                draw._obj_cache[obj.name]['target_texel'] = float(obj.uv_id_props.stretch_internal_texel)
                
        # Send a direct job to the worker to compute with new texel density
        if draw._dispatch_worker_job(props):
            draw._start_result_poller()
        else:
            stretch.rebuild(props, draw._obj_cache, bpy.context)
            
        draw._tag_redraw()
    return None

def update_stretch_target_texel(self, context):
    global _is_updating_texel, _texel_timer_fn
    if _is_updating_texel:
        return
    
    _is_updating_texel = True
    try:
        val = self.stretch_target_texel
        if self.stretch_texel_unit == 'PX_CM':
            self.stretch_internal_texel = val * 100.0
        else:
            self.stretch_internal_texel = val

        # Propagate to all selected objects
        active = context.active_object
        for obj in context.selected_objects:
            if obj != active and hasattr(obj, 'uv_id_props'):
                op = obj.uv_id_props
                op.stretch_target_texel = self.stretch_target_texel
                op.stretch_internal_texel = self.stretch_internal_texel
                op.stretch_texel_unit = self.stretch_texel_unit

        if _texel_timer_fn is not None:
            try:
                bpy.app.timers.unregister(_texel_timer_fn)
            except ValueError:
                pass
        _texel_timer_fn = _do_texel_update
        bpy.app.timers.register(_texel_timer_fn, first_interval=0.2)
    finally:
        _is_updating_texel = False

def update_stretch_texel_unit(self, context):
    global _is_updating_texel
    if _is_updating_texel:
        return
        
    _is_updating_texel = True
    try:
        internal = self.stretch_internal_texel
        if self.stretch_texel_unit == 'PX_CM':
            self.stretch_target_texel = internal / 100.0
        else:
            self.stretch_target_texel = internal

        # Propagate to all selected objects
        active = context.active_object
        for obj in context.selected_objects:
            if obj != active and hasattr(obj, 'uv_id_props'):
                op = obj.uv_id_props
                op.stretch_texel_unit = self.stretch_texel_unit
                op.stretch_target_texel = self.stretch_target_texel
                op.stretch_internal_texel = self.stretch_internal_texel
    finally:
        _is_updating_texel = False

class UVO_PG_object_properties(bpy.types.PropertyGroup):
    TEXTURE_RES_ITEMS = [
        ('256',  "256",  ""),
        ('512',  "512",  ""),
        ('1024', "1024", ""),
        ('2048', "2048", ""),
        ('4096', "4096", ""),
        ('8192', "8192", ""),
    ]
    tex_res_x: bpy.props.EnumProperty(
        name="Width",
        items=TEXTURE_RES_ITEMS,
        default='2048',
        description="Texture width (used by all overlays that work in pixel space)",
        update=update_tex_res_x,
    )
    tex_res_y: bpy.props.EnumProperty(
        name="Height",
        items=TEXTURE_RES_ITEMS,
        default='2048',
        description="Texture height (used by all overlays that work in pixel space)",
        update=update_tex_res_y,
    )
    tex_res_linked: bpy.props.BoolProperty(
        default=True,
        name="Link Resolutions",
        description="Keep texture width and height in sync",
        update=update_tex_res_x,
    )

    stretch_internal_texel: bpy.props.FloatProperty(
        default=0.0,
        min=0.0,
        description="Internal Texel Density (ALWAYS stored in px/m)",
    )
    stretch_target_texel: bpy.props.FloatProperty(
        default=0.0,
        min=0.0,
        name="Density",
        description="Target Texel Density",
        update=update_stretch_target_texel,
    )
    stretch_texel_unit: bpy.props.EnumProperty(
        name="Unit",
        items=[
            ('PX_M',  "px/m",  "Pixels per Meter"),
            ('PX_CM', "px/cm", "Pixels per Centimeter"),
        ],
        default='PX_M',
        description="Display unit for Texel Density",
        update=update_stretch_texel_unit,
    )


class UVO_PG_id_properties(bpy.types.PropertyGroup):

    is_muted: bpy.props.BoolProperty(
        default=False,
        name="Mute Overlays",
        description="Temporarily hide all overlays without changing settings",
        update=update_mute,
    )
    show_uv_id: bpy.props.BoolProperty(
        default=False,
        name="UV ID",
        description="Color each UV island distinctly",
        update=update_show_uv_id,
    )
    opacity: bpy.props.FloatProperty(
        default=0.5,
        min=0.0,
        max=1.0,
        name="Opacity",
        subtype='FACTOR',
        description="UV ID overlay transparency",
        update=update_uv_id_opacity,
    )
    overlay_mode: bpy.props.EnumProperty(
        name="Mode",
        items=[
            ('OBJECT',    "Object", "One color per object"),
            ('CONNECTED', "Island", "One color per topologically connected island"),
        ],
        description="How to assign colors to UV islands",
        update=update_uv_id,
    )
    show_intersect: bpy.props.BoolProperty(
        default=False,
        name="Intersect",
        description="Highlight overlapping UV islands",
        update=update_intersect,
    )
    intersect_opacity: bpy.props.FloatProperty(
        default=0.85,
        min=0.0,
        max=1.0,
        name="Opacity",
        subtype='FACTOR',
        description="Intersect overlay opacity",
        update=update_intersect_opacity,
    )
    intersect_uv_mode: bpy.props.EnumProperty(
        name="UV Mode",
        items=[
            ('TILED', "Tiled",
             "Fold all UV tiles into (0,1) before detection — "
             "finds overlaps between islands placed in different tiles "
             "that share the same texel space. Use for tiling/repeating textures."),
            ('UDIM',  "UDIM",
             "Each UDIM tile is independent — no coordinate folding. "
             "Use when each tile bakes to a separate texture."),
        ],
        default='TILED',
        update=update_intersect_settings,
    )
    show_padding: bpy.props.BoolProperty(
        default=False,
        name="Padding",
        description="Show padding zones — highlights islands whose padding "
                    "areas overlap, indicating potential mipmap bleed",
        update=update_padding,
    )
    padding_px: bpy.props.EnumProperty(
        name="Padding",
        items=[
            ('2',  "2 px",  ""),
            ('4',  "4 px",  ""),
            ('6',  "6 px",  ""),
            ('8',  "8 px",  ""),
            ('10', "10 px", ""),
            ('12', "12 px", ""),
            ('16', "16 px", ""),
            ('24', "24 px", ""),
            ('32', "32 px", ""),
        ],
        default='4',
        description="Minimum padding distance between islands in pixels",
        update=update_padding_settings,
    )
    show_stretch: bpy.props.BoolProperty(
        default=False,
        name="Stretch",
        description="Visualize texel density deviation from a target value",
        update=update_stretch,
    )
    stretch_mode: bpy.props.EnumProperty(
        name="Mode",
        items=[
            ('BOTH',    "Both",    "Show heatmap and checker grid simultaneously"),
            ('HEATMAP', "Heatmap", "Smooth color gradient — blue (compressed) to red (stretched)"),
            ('CHECKER', "Checker", "Warped grid that deforms with UV distortion"),
        ],
        default='BOTH',
        description="Which visual layers to display for the stretch overlay",
        update=update_stretch_mode,
    )
    stretch_opacity: bpy.props.FloatProperty(
        default=0.8,
        min=0.0,
        max=1.0,
        name="Opacity",
        subtype='FACTOR',
        description="Stretch overlay opacity",
        update=update_stretch_opacity,
    )


def update_seams_3d_mode(self, context):
    """When mode changes, update native seam visibility for all active viewports."""
    from . import draw_3d
    draw_3d.sync_native_seams_all(context)
    draw_3d.tag_3d_redraw()


def update_is_muted_3d(self, context):
    from . import draw_3d
    draw_3d.sync_native_seams_all(context)
    draw_3d.tag_3d_redraw()

class UVO_PG_3d_seam_properties(bpy.types.PropertyGroup):
    """Scene-level settings shared across all viewports."""
    
    is_muted: bpy.props.BoolProperty(
        default=False,
        name="Mute 3D Overlays",
        description="Temporarily hide all 3D overlays without changing settings",
        update=update_is_muted_3d,
    )
    
    seams_3d_mode: bpy.props.EnumProperty(
        name="Mode",
        items=[
            ('OVERLAY',  "Overlay",  "Draw UV seams alongside Blender's native seams"),
            ('OVERRIDE', "Override", "Hide native seams and show only UV seams"),
        ],
        default='OVERLAY',
        update=update_seams_3d_mode,
    )

    stretch_3d_mode: bpy.props.EnumProperty(
        name="Mode",
        items=[
            ('HEATMAP', "Heatmap", "Area & angle distortion"),
            ('CHECKER', "Checker", "Checker pattern distortion"),
            ('BOTH',    "Both",    "Heatmap tinted checker"),
        ],
        default='BOTH',
        update=lambda self, context: context.area.tag_redraw() if context.area else None,
    )

    stretch_3d_opacity: bpy.props.FloatProperty(
        default=0.8,
        min=0.0, max=1.0,
        name="Opacity",
        description="Opacity of 3D stretch overlay",
        update=lambda self, context: context.area.tag_redraw() if context.area else None,
    )


def register():
    try:
        bpy.utils.unregister_class(UVO_PG_id_properties)
        bpy.utils.unregister_class(UVO_PG_object_properties)
        bpy.utils.unregister_class(UVO_PG_3d_seam_properties)
    except RuntimeError:
        pass
    bpy.utils.register_class(UVO_PG_id_properties)
    bpy.utils.register_class(UVO_PG_object_properties)
    bpy.utils.register_class(UVO_PG_3d_seam_properties)
    bpy.types.Scene.uv_id_props = bpy.props.PointerProperty(type=UVO_PG_id_properties)
    bpy.types.Object.uv_id_props = bpy.props.PointerProperty(type=UVO_PG_object_properties)
    bpy.types.Scene.uv_3d_seam_props = bpy.props.PointerProperty(type=UVO_PG_3d_seam_properties)


def unregister():
    # Cancel any pending texel update timer
    global _texel_timer_fn
    if _texel_timer_fn is not None:
        try:
            bpy.app.timers.unregister(_texel_timer_fn)
        except Exception:
            pass
        _texel_timer_fn = None

    try:
        del bpy.types.Scene.uv_id_props
    except AttributeError:
        pass
    try:
        del bpy.types.Object.uv_id_props
    except AttributeError:
        pass
    try:
        del bpy.types.Scene.uv_3d_seam_props
    except AttributeError:
        pass
    try:
        bpy.utils.unregister_class(UVO_PG_id_properties)
        bpy.utils.unregister_class(UVO_PG_object_properties)
        bpy.utils.unregister_class(UVO_PG_3d_seam_properties)
    except RuntimeError:
        pass