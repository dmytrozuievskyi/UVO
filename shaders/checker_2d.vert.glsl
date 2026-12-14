void main() {
    v_uv = warpedUV;
    v_heatColor = color;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
}
