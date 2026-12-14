void main() {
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
