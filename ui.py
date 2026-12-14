import bpy
from . import utils


def _draw_texture_setup(layout, context):
    layout.label(text="Texture Setup")

    obj_props = context.active_object.uv_id_props if context.active_object else None

    if obj_props:
        tex_row = layout.row(align=True)
        tex_row.prop(obj_props, "tex_res_x", text="")

        link_icon = 'LINKED' if obj_props.tex_res_linked else 'UNLINKED'
        tex_row.prop(obj_props, "tex_res_linked", text="", icon=link_icon, toggle=True)

        res_y_sub = tex_row.row(align=True)
        res_y_sub.enabled = not obj_props.tex_res_linked
        res_y_sub.prop(obj_props, "tex_res_y", text="")

        td_row = layout.row(align=True)
        td_row.operator("uv.sample_stretch_texel", text="", icon='EYEDROPPER')
        td_row.separator()
        td_row.prop(obj_props, "stretch_target_texel", text="")
        td_row.prop(obj_props, "stretch_texel_unit", text="")
    else:
        layout.label(text="No active object", icon='INFO')


def _has_tex_mismatch(context) -> bool:
    """Return True if selected objects have differing texture/texel settings."""
    sel = [o for o in context.selected_objects if hasattr(o, 'uv_id_props')]
    if len(sel) <= 1:
        return False
    ref = sel[0].uv_id_props
    return any(
        op.tex_res_x != ref.tex_res_x
        or op.tex_res_y != ref.tex_res_y
        or op.stretch_internal_texel != ref.stretch_internal_texel
        for op in (o.uv_id_props for o in sel[1:])
    )


def _get_2d_warnings(context) -> list[str]:
    """Return active warning messages for the 2D UV overlay."""
    if context.mode != 'EDIT_MESH':
        return []
    props = context.scene.uv_id_props
    warnings = []
    if (props.show_stretch or props.show_padding) and _has_tex_mismatch(context):
        warnings.append("Objects have different texture settings")
    return warnings


def _get_3d_warnings(context) -> list[str]:
    """Return active warning messages for the 3D overlay."""
    if context.mode != 'EDIT_MESH':
        return []
    props = context.scene.uv_3d_seam_props
    space = context.space_data
    active = not props.is_muted

    from .overlays import draw_3d, stretch
    vp_enabled = draw_3d.is_active_in_space(space)
    stretch_vp_enabled = draw_3d.is_stretch_active_in_space(space)

    warnings = []
    if stretch_vp_enabled and _has_tex_mismatch(context):
        warnings.append("Objects have different texture settings")

    if active and (stretch_vp_enabled or vp_enabled):
        edit_names = [
            o.name for o in (getattr(context, 'objects_in_mode', None) or ())
            if o.type == 'MESH'
        ]
        stretch_hidden = stretch_vp_enabled and stretch.has_topo_modified_3d(edit_names)
        seams_hidden = vp_enabled and draw_3d.has_hidden_seams(edit_names)
        if stretch_hidden or seams_hidden:
            warnings.append("Overlay hidden by active modifiers")

    return warnings


def _draw_warnings(layout, messages):
    """Draw warning rows at the bottom of a panel under a single separator."""
    if not messages:
        return
    layout.separator()
    for msg in messages:
        warn = layout.row(align=True)
        warn.alert = True
        warn.label(text=msg, icon='ERROR')


def _draw_header_mute_popover(layout, native_on, is_active, operator_id, popover_panel, add_spacer=False, has_warning=False):
    pkg   = utils.get_addon_module()
    pcoll = pkg.preview_collections.get("main") if pkg else None

    if add_spacer:
        layout.separator_spacer()

    row = layout.row(align=True)
    btn = row.row(align=True)
    btn.active = native_on

    if pcoll:
        if is_active:
            from .overlays import worker_ipc
            if worker_ipc.is_busy():
                frame = worker_ipc.get_busy_frame() % 12
                icon_id = pcoll[f"clock_frame_{frame:02d}"].icon_id
            elif has_warning and "warning" in pcoll:
                icon_id = pcoll["warning"].icon_id
            else:
                icon_id = pcoll["uv_overlay_on"].icon_id
        else:
            icon_id = pcoll["uv_overlay_off"].icon_id

        btn.operator(
            operator_id,
            text="",
            icon_value=icon_id,
            depress=is_active,
        )
    else:
        btn.operator(
            operator_id,
            text="",
            icon='ERROR' if (is_active and has_warning) else 'GROUP_UVS',
            depress=is_active,
        )

    row.popover(panel=popover_panel, text="")


class IMAGE_PT_uv_id_overlay(bpy.types.Panel):
    bl_label       = "UV ID Overlay"
    bl_idname      = "IMAGE_PT_uv_id_overlay"
    bl_space_type  = 'IMAGE_EDITOR'
    bl_region_type = 'HEADER'
    bl_ui_units_x  = 12

    def draw(self, context):
        layout = self.layout
        props  = context.scene.uv_id_props
        space  = context.space_data

        native_on = hasattr(space, 'overlay') and space.overlay.show_overlays
        if not native_on:
            layout.label(text="Enable Overlays first", icon='INFO')
            return

        if context.mode != 'EDIT_MESH':
            layout.label(text="Enter Edit Mode to use", icon='INFO')
            return

        active = not props.is_muted

        _draw_texture_setup(layout, context)

        layout.separator()

        layout.label(text="UV ID")

        row_uv = layout.row(align=False)
        row_uv.prop(props, "show_uv_id", text="")

        content_uv = row_uv.row(align=False)
        content_uv.enabled = props.show_uv_id and active


        split_fac = 0.5

        split_uv = content_uv.split(factor=split_fac, align=False)
        split_uv.prop(props, "overlay_mode", text="")
        split_uv.prop(props, "opacity", text="", slider=True)

        layout.label(text="Intersect")

        row_int = layout.row(align=False)

        row_int.prop(props, "show_intersect", text="")

        content_int = row_int.row(align=False)
        content_int.enabled = props.show_intersect and active

        split_int = content_int.split(factor=split_fac, align=False)

        split_int.prop(props, "intersect_uv_mode", text="")
        split_int.prop(props, "intersect_opacity", text="", slider=True)

        row_pad = layout.row(align=False)

        row_pad.prop(props, "show_padding", text="")

        content_pad = row_pad.row(align=False)
        content_pad.enabled = props.show_padding and active

        split_pad = content_pad.split(factor=split_fac, align=False)

        lbl_row = split_pad.row()
        lbl_row.alignment = 'LEFT'
        lbl_row.label(text=" Padding:")

        split_pad.prop(props, "padding_px", text="")

        layout.label(text="Stretch")

        row_str = layout.row(align=False)
        row_str.prop(props, "show_stretch", text="")

        content_str = row_str.row(align=False)
        content_str.enabled = props.show_stretch and active

        split_str = content_str.split(factor=split_fac, align=False)
        split_str.prop(props, "stretch_mode", text="")
        split_str.prop(props, "stretch_opacity", text="", slider=True)

        _draw_warnings(layout, _get_2d_warnings(context))


def draw_header_button(self, context):
    if context.space_data.type != 'IMAGE_EDITOR':
        return

    props     = context.scene.uv_id_props
    space     = context.space_data
    native_on = hasattr(space, 'overlay') and space.overlay.show_overlays
    is_active = (not props.is_muted) and native_on

    _draw_header_mute_popover(
        self.layout, native_on, is_active,
        "uv.toggle_overlay", "IMAGE_PT_uv_id_overlay", add_spacer=True,
        has_warning=is_active and bool(_get_2d_warnings(context)),
    )


class VIEW3D_PT_uv_seams_overlay(bpy.types.Panel):
    bl_label       = "3D Overlay"
    bl_idname      = "VIEW3D_PT_uv_seams_overlay"
    bl_space_type  = 'VIEW_3D'
    bl_region_type = 'HEADER'
    bl_ui_units_x  = 12

    def draw(self, context):
        layout = self.layout
        props  = context.scene.uv_3d_seam_props
        space  = context.space_data
        
        native_on = hasattr(space, 'overlay') and space.overlay.show_overlays
        if not native_on:
            layout.label(text="Enable Overlays first", icon='INFO')
            return
            
        if context.mode != 'EDIT_MESH':
            layout.label(text="Enter Edit Mode to use", icon='INFO')
            return

        active = not props.is_muted
        
        from .overlays import draw_3d
        vp_enabled = draw_3d.is_active_in_space(space)
        stretch_vp_enabled = draw_3d.is_stretch_active_in_space(space)
        prefs = utils.get_addon_prefs(context)
        
        _draw_texture_setup(layout, context)

        layout.separator()

        layout.label(text="Stretch")

        row_str = layout.row(align=False)
        icon_str = 'CHECKBOX_HLT' if stretch_vp_enabled else 'CHECKBOX_DEHLT'
        row_str.operator(
            "view3d.toggle_uv_stretch_overlay",
            text="",
            icon=icon_str,
            emboss=False
        )

        content_str = row_str.row(align=False)
        content_str.enabled = stretch_vp_enabled and active

        split_fac = 0.5
        split_str = content_str.split(factor=split_fac, align=False)
        split_str.prop(props, "stretch_3d_mode", text="")
        split_str.prop(props, "stretch_3d_opacity", text="", slider=True)

        layout.separator()

        layout.label(text="UV Seam")
        
        row_seam = layout.row(align=False)
        icon = 'CHECKBOX_HLT' if vp_enabled else 'CHECKBOX_DEHLT'
        row_seam.operator(
            "view3d.toggle_uv_seams_overlay",
            text="",
            icon=icon,
            emboss=False
        )
        
        content_seam = row_seam.row(align=False)
        content_seam.enabled = vp_enabled and active
        
        split_seam = content_seam.split(factor=0.5, align=False)
        split_seam.prop(props, "seams_3d_mode", text="")
        split_seam.prop(prefs, "seams_3d_opacity", text="", slider=True)
        
        _draw_warnings(layout, _get_3d_warnings(context))


def draw_3d_header_button(self, context):
    if context.space_data.type != 'VIEW_3D':
        return

    props     = context.scene.uv_3d_seam_props
    native_on = hasattr(context.space_data, 'overlay') and context.space_data.overlay.show_overlays
    is_active = (not props.is_muted) and native_on

    _draw_header_mute_popover(
        self.layout, native_on, is_active,
        "view3d.toggle_uvo_3d_mute", "VIEW3D_PT_uv_seams_overlay", add_spacer=False,
        has_warning=is_active and bool(_get_3d_warnings(context)),
    )


def register():
    bpy.utils.register_class(IMAGE_PT_uv_id_overlay)
    bpy.types.IMAGE_HT_tool_header.append(draw_header_button)
    
    bpy.utils.register_class(VIEW3D_PT_uv_seams_overlay)
    bpy.types.VIEW3D_HT_tool_header.append(draw_3d_header_button)


def unregister():
    bpy.types.VIEW3D_HT_tool_header.remove(draw_3d_header_button)
    bpy.utils.unregister_class(VIEW3D_PT_uv_seams_overlay)
    
    bpy.types.IMAGE_HT_tool_header.remove(draw_header_button)
    bpy.utils.unregister_class(IMAGE_PT_uv_id_overlay)