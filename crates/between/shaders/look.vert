#version 460
// (Diagnosis, `DS_RENDER_BETWEEN_LOOK`.) What a vertex program sees of a stretch of the game's memory, by way of the table of windows as the engine's own programs do: as constants, the same for
// every vertex.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Table { uint64_t w[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer Seen { uint v[]; };
layout(push_constant) uniform Constants {
    Table table;
    uint64_t from; // from the table's first address on
    Seen to;
    uint first;
};
void main() {
    Words w = Words((table.w[uint(from >> 16)] & 0xFFFFFFFFFFFFul) + (from & 0xFFFFul));
    uint l[16];
    for (uint k = 0u; k < 16u; k++) l[k] = w.v[first + k];
    to.v[first + uint(gl_VertexIndex)] = l[gl_VertexIndex];
    gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
    gl_PointSize = 1.0;
}
